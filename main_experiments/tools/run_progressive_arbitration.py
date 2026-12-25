#!/usr/bin/env python3
"""Validate local datasets, then launch existing evaluators with one frozen mode."""
import argparse
from dataclasses import asdict
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

# Model-side settings, fixed for every reported run unless overridden (ablations of the backbone itself):
# PA_RECENT_FRAMES   newest frames given to the model (default 6; EfficientStream keeps a 32-chunk window)
# PA_DOWNSAMPLE_MODE MiniCPM visual-token compression (default 16x; 4x keeps 4 times more tokens per frame)
# PA_MAX_SLICE_NUMS  MiniCPM high-resolution slices per frame (default 1)
RECENT = os.environ.get('PA_RECENT_FRAMES', '6')

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from lib.minicpm.progressive_arbitration import CONFIG, MODE, BASELINE_MODE, DEFINITION, SYSTEM_DEFINITION

BENCHMARKS = ('ovo','streamingbench','streambench_v03','videomme','longvideobench','egoschema')


def path(env, default=None):
    value = os.environ.get(env, default)
    if not value:
        raise ValueError(f'Set {env} to the verified local dataset path; no guessed path is used.')
    p = Path(value)
    if not p.is_absolute():
        p = ROOT / p
    if not p.exists():
        raise FileNotFoundError(f'{env}: missing {p}')
    return str(p)


def specification(bench, limit=0):
    prefix = 'main_experiments.minicpm_v46.'
    if bench == 'ovo':
        annotation = path('OVO_ANNO_PATH','data/ovo_bench/ovo_bench_new.json')
        videos = path('OVO_CHUNKED_DIR','data/ovo_bench/chunked_videos')
        rows = json.loads(Path(annotation).read_text())
        tasks = []
        for row in rows:
            names = ([f"{row['id']}_{j}.mp4" for j in range(len(row['test_info']))]
                     if 'test_info' in row else [f"{row['id']}.mp4"])
            tasks.extend(dict(video_path=str(Path(videos)/name)) for name in names)
        args = ['--anno_path',annotation,'--chunked_dir',videos,'--recent_frames_only',RECENT,
                '--chunk_duration','1','--fps','1','--max_qa_tokens','256']
        if limit:
            args += ['--max_samples_total',str(limit)]
        return prefix+'ovo.eval_prism_exact_recent',args,tasks
    if bench == 'streamingbench':
        annotation = path('STREAMINGBENCH_ANNO_PATH','data/streamingbench/questions_real.json')
        videos = path('STREAMINGBENCH_VIDEO_DIR','data/streamingbench/videos')
        mod = importlib.import_module(prefix+'streamingbench.eval_baseline_dist')
        tasks,_ = mod._load_tasks(annotation,videos)
        return prefix+'streamingbench.eval_adaptive_dist', ['--anno-path',annotation,'--video-dir',videos,
            '--recent-frames-only',RECENT,'--context-time','-1','--max-samples',str(limit),'--max-qa-tokens','256'],tasks
    if bench == 'streambench_v03':
        annotation = path('STREAMBENCH_V03_ANNOTATIONS','data/streambench_v0_3/streaming_bench_v0.3.json')
        videos = path('STREAMBENCH_V03_DATA_ROOT','data/streambench_v0_3')
        mod = importlib.import_module(prefix+'streambench_v03.eval_streambench_v03_smoke')
        tasks = mod._load_tasks(Path(annotation),Path(videos),0,0,'',0)
        if os.environ.get('PRISM_UNIFIED') != '1' and os.environ.get('PRISM_SHALLOWSTREAM') != '1' and os.environ.get('PRISM_VOI') != '1':
            print('WARNING: open-ended samples use logged Exact Recent-6 fallback; this is NOT option arbitration on those samples.')
        return prefix+'streambench_v03.eval_streambench_v03_smoke',['--anno-path',annotation,'--data-root',videos,
            '--methods','prism','--max-videos','0','--max-questions',str(limit),'--recent-window','6','--max-new-tokens','256'],tasks
    if bench == 'videomme':
        annotation = path('VIDEOMME_ANNOTATION_PARQUET','data/video_mme/videomme/test-00000-of-00001.parquet')
        videos = path('VIDEOMME_VIDEO_DIR','data/video_mme/videos')
        mod = importlib.import_module(prefix+'videomme.eval_videomme_dist')
        tasks = mod._load_tasks(SimpleNamespace(annotation_parquet=annotation,video_dir=videos,max_samples=0))
        args = ['--annotation-parquet',annotation,'--video-dir',videos]
    elif bench == 'longvideobench':
        annotation = path('LVB_ANNOTATION_JSON','data/longvideobench/lvb_val.json')
        videos = path('LVB_DATA_ROOT','data/longvideobench')
        mod = importlib.import_module(prefix+'longvideobench.eval_longvideobench_dist')
        tasks = mod._load_tasks(SimpleNamespace(annotation_json=annotation,data_root=videos,require_gt=True,max_subtitle_chars=0,max_samples=0))
        args = ['--annotation-json',annotation,'--data-root',videos,'--max-subtitle-chars','0']
    else:
        annotation = path('EGOSCHEMA_ANNOTATION_JSON','reports/egoschema_subset_annotations.json')
        videos = path('EGOSCHEMA_VIDEO_DIR','data/egoschema/videos')
        mod = importlib.import_module(prefix+'egoschema.eval_egoschema_dist')
        tasks = mod._load_tasks(SimpleNamespace(annotation_json=annotation,video_dir=videos,max_samples=0))
        if len(tasks) != 500 or len({t['video_id'] for t in tasks}) != 500:
            raise ValueError('EgoSchema requires exactly 500 unique labeled subset videos')
        args = ['--annotation-json',annotation,'--video-dir',videos,'--dataset-name','Subset']
    return mod.__name__,args+['--recent-frames-only',RECENT,'--max-samples',str(limit),'--max-qa-tokens','256'],tasks


def run_shards(command, env, output, shards):
    """StreamBench split by video across GPUs (one process each), merged into one results file for the judge."""
    visible = [d for d in env.get('CUDA_VISIBLE_DEVICES','').split(',') if d] or [str(i) for i in range(shards)]
    if len(visible) < shards:
        raise ValueError(f'STREAMBENCH_SHARDS={shards} needs {shards} visible GPUs, got {visible}')
    # Drop only '--output-dir <dir>': cutting the command there also lost '--qa-model', so every sharded run with
    # QA_MODEL silently used the default MiniCPM-V-4.6 (all StreamBench runs before this fix).
    at = command.index('--output-dir')
    base = command[:at] + command[at+2:]
    model = env.get('QA_MODEL')
    if model and base[base.index('--qa-model')+1:][:1] != [model]:
        raise ValueError(f'QA_MODEL={model} did not reach the shard command: {base}')
    workers = []
    for i in range(shards):
        shard_env = dict(env, CUDA_VISIBLE_DEVICES=visible[i], HIP_VISIBLE_DEVICES=visible[i])
        shard_dir = output/f'shard_{i}'
        log = (output/f'shard_{i}.log').open('a')  # appended when a timed-out run is resumed
        cmd = base + ['--output-dir',str(shard_dir),'--num-shards',str(shards),'--shard-index',str(i)]
        workers.append((subprocess.Popen(cmd,cwd=ROOT,env=shard_env,stdout=log,stderr=subprocess.STDOUT,text=True),log))
    print(f'Launched {shards} StreamBench shards; logs in {output}/shard_*.log',flush=True)
    codes = [p.wait() for p,_log in workers]
    for _p,log in workers:
        log.close()
    with (output/'run.log').open('w') as merged_log:
        for i in range(shards):
            merged_log.write((output/f'shard_{i}.log').read_text())
    rows, config = [], None
    for i in range(shards):
        part = output/f'shard_{i}'/'streambench_v0_3_smoke_results.json'
        if not part.exists():
            raise SystemExit(f'Shard {i} wrote no results; see {output}/shard_{i}.log')
        payload = json.loads(part.read_text())
        config = config or payload.get('config')
        rows += payload['results']
    rows.sort(key=lambda r:(r['video_index'],r['breakpoint_index']))
    (output/'streambench_v0_3_smoke_results.json').write_text(json.dumps(
        dict(config=config,shards=shards,shard_exit_codes=codes,results=rows),indent=2,ensure_ascii=False))
    print(f'Merged {len(rows)} StreamBench questions from {shards} shards (exit codes {codes})',flush=True)
    return max(codes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('benchmark',choices=BENCHMARKS)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--baseline',action='store_true')
    parser.add_argument('--oasis',action='store_true',help='Recent-6 + OASIS hierarchical event memory baseline')
    parser.add_argument('--voi',action='store_true',help='PRISM-VoI: value-of-information memory (semantic entropy)')
    parser.add_argument('--shallowstream',action='store_true',help='ShallowStream ported to MiniCPM-V-4.6')
    parser.add_argument('--unified',action='store_true',help='Format-agnostic PRISM (MCQ and open-ended)')
    parser.add_argument('--oasis-paper',action='store_true',help='OASIS with the paper NowWindow (8 s at 2 fps)')
    parser.add_argument('--max-samples',type=int,default=int(os.environ.get('MAX_SAMPLES','0')))
    args = parser.parse_args()
    baseline = args.baseline or os.environ.get('PRISM_BASELINE') == '1'
    unified = args.unified or os.environ.get('PRISM_UNIFIED') == '1'
    shallowstream = args.shallowstream or os.environ.get('PRISM_SHALLOWSTREAM') == '1'
    voi = args.voi or os.environ.get('PRISM_VOI') == '1'
    oasis_paper = args.oasis_paper or os.environ.get('PRISM_OASIS') == 'paper'
    oasis = oasis_paper or args.oasis or os.environ.get('PRISM_OASIS') == '1'
    if oasis and (baseline or args.benchmark not in ('ovo','streamingbench','egoschema','streambench_v03')):
        raise ValueError('OASIS is wired for ovo, streamingbench, egoschema and streambench_v03 only, and excludes the Recent-6 control')
    module, extra, tasks = specification(args.benchmark,args.max_samples)
    if not tasks:
        raise ValueError('Empty dataset')
    missing = [t['video_path'] for t in tasks if not Path(t['video_path']).is_file()]
    if missing:
        raise FileNotFoundError(f'{len(missing)} missing videos; first: {missing[:10]}')
    print(f'Validated {len(tasks)} tasks for {args.benchmark}',flush=True)
    if args.check:
        return
    from lib.minicpm import oasis_memory
    from lib.minicpm import prism_unified
    if unified and (baseline or oasis):
        raise ValueError('PRISM_UNIFIED excludes the Recent-6 control and OASIS modes')
    mode = (BASELINE_MODE if baseline else oasis_memory.PAPER_MODE if oasis_paper
            else oasis_memory.MODE if oasis else prism_unified.MODE if unified else MODE)
    if shallowstream:
        from lib.minicpm import shallowstream as shallowstream_module
        mode = shallowstream_module.MODE
    if voi:
        from lib.minicpm import prism_voi
        mode = prism_voi.MODE
    job = os.environ.get('SLURM_JOB_ID',str(time.time_ns()))
    output = ROOT/'reports/progressive_arbitration'/args.benchmark/(
        f'recent{RECENT}_' if mode==BASELINE_MODE else 'oasis_paper_' if oasis_paper else 'recent6_oasis_' if oasis
        else 'prism_voi_' if voi else 'shallowstream_' if shallowstream else 'prism_unified_' if unified else 'prism_')
    output = output.with_name(output.name+job)
    resume = os.environ.get('RESUME_DIR')
    if resume:
        # Continue an interrupted or error-pruned run in place: evaluators skip questions already in their checkpoints.
        output = Path(resume) if Path(resume).is_absolute() else ROOT/resume
        if not output.is_dir():
            raise FileNotFoundError(f'RESUME_DIR {output} does not exist')
        previous = json.loads((output/'run_config.json').read_text()).get('mode')
        if previous != mode:
            raise ValueError(f'RESUME_DIR was run with mode {previous!r}, not {mode!r}')
    else:
        output.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ)
    env.update(MINICPM_ADAPTIVE_MODE=mode, STREAMBENCH_PRISM_MODE=mode,
        MINICPM_ADAPTIVE_MIN_WINDOW=RECENT,MINICPM_ADAPTIVE_MID_WINDOW=RECENT,MINICPM_ADAPTIVE_MAX_WINDOW=RECENT,
        MINICPM_EXACT_RECENT_CANDIDATE_FPS='4.0',MINICPM_PSM_EXACT_RECENT_PRESERVE_SOURCE_IDS='1',
        QWEN_EXACT_RECENT_DECODE='0',MINICPM_DOWNSAMPLE_MODE=os.environ.get('PA_DOWNSAMPLE_MODE','16x'),
        MINICPM_MAX_SLICE_NUMS=os.environ.get('PA_MAX_SLICE_NUMS','1'),
        MINICPM_SEED='42',PYTHONHASHSEED='42',ATTN_IMPLEMENTATION='sdpa')
    if args.benchmark == 'streambench_v03' and env.get('STREAMBENCH_ONLY_KEYS'):
        extra += ['--only-keys', env['STREAMBENCH_ONLY_KEYS']]
    if args.benchmark in ('ovo','streamingbench'):
        extra += ['--adaptive-mode',mode,'--adaptive-min-window','6','--adaptive-mid-window','6','--adaptive-max-window','6']
    elif args.benchmark != 'streambench_v03':
        extra += ['--mode',mode]
    extra += ['--result_dir' if args.benchmark=='ovo' else '--output-dir',str(output)]
    if env.get('QA_MODEL'):  # Second backbone, e.g. Qwen/Qwen3-VL-8B-Instruct (default: each evaluator's MiniCPM-V-4.6).
        if args.benchmark not in ('ovo','streamingbench','streambench_v03'):
            raise ValueError('QA_MODEL is wired for ovo, streamingbench and streambench_v03 only')
        extra += ['--model_path' if args.benchmark=='ovo' else '--qa-model',env['QA_MODEL']]
    processes = 1 if args.benchmark=='streambench_v03' else int(env.get('NUM_PROCESSES','4'))
    if processes > 1:
        command = [sys.executable,'-m','accelerate.commands.launch','--num_processes',str(processes),
            '--num_machines','1','--main_process_port',str(29000+int(job)%2000),'--multi_gpu','--mixed_precision','bf16','--module',module]
    else:
        command = [sys.executable,'-m',module]
    command += extra
    manifest = dict(config=asdict(CONFIG),mode=mode,benchmark=args.benchmark,command=command,
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        latency_definition=DEFINITION,system_definition=SYSTEM_DEFINITION,
        environment={k:v for k,v in env.items() if k.startswith(('MINICPM_','ROCM_','MIOPEN_','SLURM_','HIP_','CUDA_','ATTN_','HF_HOME','OASIS_','OVO_'))})
    if unified:
        manifest.update(config=asdict(prism_unified.config_from_env()))
    if voi:
        manifest.update(config=asdict(prism_voi.config_from_env()), latency_definition=prism_voi.DEFINITION)
    if shallowstream:
        manifest.update(config=asdict(shallowstream_module.CONFIG), method_source=shallowstream_module.SOURCE,
                        latency_definition=shallowstream_module.DEFINITION,
                        system_definition=shallowstream_module.SYSTEM_DEFINITION)
    if oasis:
        manifest.update(config=asdict(oasis_memory.config_from_env(paper=oasis_paper)),latency_definition=oasis_memory.DEFINITION,
                        system_definition=oasis_memory.SYSTEM_DEFINITION,
                        method_source='OASIS arXiv:2604.17052; github.com/Solus-sano/OASIS@dbd342c')
    manifest_name = f'run_config_resume_{job}.json' if resume else 'run_config.json'
    (output/manifest_name).write_text(json.dumps(manifest,indent=2))
    print('RESULT_DIR='+str(output),flush=True)
    start = time.perf_counter()
    shards = int(env.get('STREAMBENCH_SHARDS','1')) if args.benchmark=='streambench_v03' else 1
    if shards > 1:
        status = run_shards(command, env, output, shards)
    else:
        with (output/'run.log').open('a' if resume else 'w') as log:
            process = subprocess.Popen(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in process.stdout:
                print(line,end='',flush=True)
                log.write(line)
                log.flush()
            status = process.wait()
    (output/'job_timing.json').write_text(json.dumps(dict(evaluator_wall_seconds=time.perf_counter()-start,exit_code=status)))
    if status:
        raise SystemExit(status)
    from main_experiments.tools.summarize_progressive_arbitration import summarize_directory
    summary = summarize_directory(output,args.benchmark)
    if summary['errors']:
        raise SystemExit(f"Evaluation recorded {summary['errors']} sample errors; inspect {output}/run.log")


if __name__=='__main__':
    main()
