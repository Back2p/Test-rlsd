#!/usr/bin/env python3
"""Prepare pinned SkyRL or plan a matched Endless baseline/RLSD run."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = dict(line.split("=",1) for line in (ROOT/"upstreams.lock").read_text().splitlines() if line and not line.startswith("#"))
PATCH = ROOT/"patches/skyrl_fc591709_terminal_rlsd.patch"

def git(path, *args, check=True):
    return subprocess.run(["git","-C",str(path),*args],check=check,text=True,capture_output=True)

def pinned(path,key):
    path=path.resolve(strict=True)
    if git(path,"rev-parse","HEAD").stdout.strip()!=LOCK[key]:
        raise ValueError(f"{key} mismatch; use the exact commit in upstreams.lock")
    return path

def patch_ok(path, reverse):
    args=["apply","--unidiff-zero","--check"]
    if reverse: args+=["--reverse"]
    return git(path,*args,str(PATCH),check=False).returncode==0

def prepare(sky):
    sky=pinned(sky,"skyrl_commit")
    if git(sky,"status","--porcelain").stdout.strip():
        raise ValueError("prepare requires a clean, dedicated SkyRL checkout")
    if not patch_ok(sky,False):raise ValueError("base patch did not apply")
    git(sky,"apply","--unidiff-zero",str(PATCH))
    if not patch_ok(sky,True):raise ValueError("patch reverse-check failed")
    print("Prepared exact SkyRL pin; no training was started.")

def ready(sky):
    sky=pinned(sky,"skyrl_commit")
    expected={l.split(" b/",1)[1] for l in PATCH.read_text().splitlines() if l.startswith("diff --git a/")}
    observed=set(git(sky,"diff","--name-only","HEAD").stdout.splitlines())
    extras=git(sky,"ls-files","--others","--exclude-standard").stdout.splitlines()
    if observed!=expected or extras or not patch_ok(sky,True):
        raise ValueError("SkyRL checkout must contain just the bundled patch, no unrelated edits")
    if git(sky,"diff","--cached","--quiet",check=False).returncode!=0:
        raise ValueError("Do not stage edits in the dedicated SkyRL checkout")
    # A reverse check alone can allow extra edits in a touched file.
    with tempfile.TemporaryDirectory(prefix="terminal-rlsd-patch-") as tmp:
        scratch=Path(tmp)
        for name in expected:
            p=scratch/name
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(subprocess.check_output(["git","-C",str(sky),"show","HEAD:"+name]))
        subprocess.run(["git","apply","--no-index","--unidiff-zero",str(PATCH)],cwd=scratch,check=True,capture_output=True)
        if any((scratch/name).read_bytes()!=(sky/name).read_bytes() for name in expected):
            raise ValueError("Patched checkout differs byte-for-byte from the bundled patch")
    return sky

def check_dataset(dataset,task_root):
    import pyarrow.parquet as pq
    root=task_root.resolve(strict=True)
    t=pq.ParquetFile(dataset)
    columns=["prompt","env_class","reward_spec","extra_info"]
    if not set(columns).issubset(t.schema_arrow.names):raise ValueError("Parquet schema does not match the Endless contract")
    count=0; tasks=set()
    for b in t.iter_batches(columns=columns,batch_size=128):
        for row in b.to_pylist():
            count+=1
            if row["env_class"]!="endless":raise ValueError(f"row {count}: env_class must be endless")
            x=row["extra_info"]; p=row["prompt"]; reward=row["reward_spec"]
            if not isinstance(x,dict) or not isinstance(reward,dict) or not isinstance(p,list) or not p:
                raise ValueError(f"row {count}: invalid nested schema")
            if any(not isinstance(y,dict) or y.get("role") not in ("system","user") or not isinstance(y.get("content"),str) for y in p):
                raise ValueError(f"row {count}: prompts must contain public system/user messages")
            g=x.get("oracle_guideline")
            if not isinstance(g,str) or not g.strip() or g.strip() in "\n".join(y["content"] for y in p):
                raise ValueError(f"row {count}: oracle missing or leaked into student prompt")
            task_id=x.get("task_id")
            if not isinstance(task_id,str) or not task_id or "/" in task_id or task_id in (".",".."):
                raise ValueError(f"row {count}: invalid task ID")
            task=Path(x["task_dir"]).resolve(strict=True)
            if not task.is_relative_to(root) or task.name!=task_id or not (task/"task.json").is_file():
                raise ValueError(f"row {count}: task directory must be an approved local task under --task-root")
            if reward.get("method")!="rule" or Path(reward.get("ground_truth","")).resolve()!=task:
                raise ValueError(f"row {count}: mismatched verifier task")
            tasks.add(task_id)
    if not count:raise ValueError("empty training dataset")
    return dict(rows=count,task_ids=len(tasks))

def contents_hash(path):
    with path.open("rb") as f:
        digest=hashlib.sha256()
        for block in iter(lambda: f.read(1 << 20), b""):digest.update(block)
        return digest.hexdigest()

def plan(a):
    if a.lambda_decay_steps < 0 or (a.lambda_decay_steps and a.condition != "rlsd"):
        raise ValueError("--lambda-decay-steps must be non-negative and is only available for --condition rlsd")
    sky=ready(a.skyrl)
    endless=pinned(a.endless,"endless_commit")
    if git(endless,"status","--porcelain").stdout.strip():raise ValueError("Endless checkout must be clean")
    model=a.model.resolve(strict=True);data=a.dataset.resolve(strict=True)
    if not (model/"config.json").is_file() or not data.is_file():raise ValueError("explicit local model and Parquet required")
    for x in [str(model),str(data),str(a.output.resolve())]:
        if not x.startswith("/") or any(c in x for c in "\n\r,[]={}"):
            raise ValueError("path incompatible with Hydra overrides")
    data_info=check_dataset(data,a.task_root)
    if a.gpus < 1 or a.batch_size % a.gpus:
        raise ValueError("batch size must divide evenly across policy GPUs")
    if min(a.gpus,a.tp,a.samples,a.epochs,a.batch_size,a.max_turns,a.max_generate_tokens,a.max_input_tokens,a.max_prompt_tokens)<1 or a.tp>a.gpus or a.samples<2 or not 0<=a.lam<=1 or not 0<=a.clip<1:
        raise ValueError("invalid run settings; GRPO requires at least 2 samples per prompt")
    signed=a.condition=="hindsight-rlsd-signed"
    hindsight=signed or a.condition in ("hindsight","hindsight-rlsd")
    critic=a.critic_model.resolve(strict=True) if a.critic_model else None
    if hindsight and (critic is None or not (critic/"config.json").is_file() or a.max_turns<2):
        raise ValueError("hindsight requires an explicit local critic model and at least two turns")
    if critic is not None and any(c in str(critic) for c in "\n\r,[]={}"):
        raise ValueError("critic path incompatible with Hydra overrides")
    if min(a.critic_max_input,a.critic_max_output)<1:
        raise ValueError("invalid critic token budget")
    run_slug = f"rlsd-decay-{a.lambda_decay_steps}" if a.lambda_decay_steps else a.condition
    out=a.output.resolve()/run_slug
    executable=endless/"train/main_endless.py"
    config=sky/"skyrl-train/skyrl_train/config"
    if not executable.is_file() or not (config/"ppo_base_config.yaml").is_file():
        raise ValueError("missing pinned launcher/config")
    opts=[
        "trainer.algorithm.advantage_estimator=grpo",
        f"trainer.seed={a.seed}",
        "trainer.algorithm.use_kl_loss=false",
        f"trainer.terminal_rlsd.enabled={'true' if a.condition not in ('baseline','hindsight') else 'false'}",
        f"trainer.terminal_rlsd.hindsight_enabled={'true' if hindsight else 'false'}",
        f"trainer.terminal_rlsd.hindsight_sign_aware={'true' if signed else 'false'}",
        f"trainer.terminal_rlsd.critic_model={critic if critic else 'null'}",
        f"trainer.terminal_rlsd.critic_max_input={a.critic_max_input}",
        f"trainer.terminal_rlsd.critic_max_output={a.critic_max_output}",
        f"trainer.terminal_rlsd.context={a.teacher_context}",
        f"trainer.terminal_rlsd.mode={'centered' if a.condition=='rlsd-centered' else 'legacy'}",
        f"trainer.terminal_rlsd.lambda={a.lam}",
        f"trainer.terminal_rlsd.lambda_decay_steps={a.lambda_decay_steps}",
        f"trainer.terminal_rlsd.reweight_clip_range={a.clip}",
        "trainer.terminal_rlsd.oracle_required=true",
        f"data.train_data=[{data}]", "data.val_data=[]",
        f"trainer.policy.model.path={model}",
        "trainer.resume_mode=none", "trainer.eval_before_train=false", "trainer.eval_interval=-1",
        f"trainer.ckpt_path={out/'checkpoints'}",f"trainer.export_path={out/'exports'}",
        f"trainer.placement.policy_num_gpus_per_node={a.gpus}", "trainer.placement.colocate_policy_ref=true",
        f"trainer.placement.ref_num_gpus_per_node={a.gpus}", "trainer.placement.colocate_all=false",
        f"trainer.epochs={a.epochs}", f"trainer.train_batch_size={a.batch_size}",
        f"trainer.policy_mini_batch_size={a.batch_size}", "trainer.update_epochs_per_batch=1",
        "trainer.micro_train_batch_size_per_gpu=1", "trainer.micro_forward_batch_size_per_gpu=1",
        f"trainer.max_prompt_length={a.max_prompt_tokens}", "trainer.logger=console",
        "generator.use_conversation_multi_turn=true", "generator.batched=false",
        "generator.async_engine=true", "generator.run_engines_locally=true",
        "generator.num_inference_engines=1",
        f"generator.inference_engine_tensor_parallel_size={a.tp}",
        f"generator.n_samples_per_prompt={a.samples}", f"generator.max_turns={a.max_turns}",
        f"generator.max_input_length={a.max_input_tokens}",
        f"generator.sampling_params.max_generate_length={a.max_generate_tokens}",
        "generator.sampling_params.temperature=0.7", "generator.sampling_params.top_p=0.95",
        '+generator.sampling_params.stop=["</command>"]',
        "+generator.sampling_params.include_stop_str_in_output=true",
    ]
    argv=[sys.executable,str(executable),"--config-dir",str(config),"--config-name","ppo_base_config",*opts]
    env=dict(os.environ)
    env["PYTHONPATH"]=os.pathsep.join(map(str,[ROOT/"src",sky/"skyrl-train",sky/"skyrl-gym",endless]))
    report=dict(condition=a.condition,run_slug=run_slug,lambda_decay_steps=a.lambda_decay_steps,
                argv=argv,patch_sha256=contents_hash(PATCH),dataset_sha256=contents_hash(data),dataset=data_info)
    print(json.dumps(report,indent=2)); return argv,env,out,report

def main():
    p=argparse.ArgumentParser()
    sp=p.add_subparsers(dest="command",required=True)
    b=sp.add_parser("prepare");b.add_argument("--skyrl",required=True,type=Path)
    s=sp.add_parser("run")
    for k in ("skyrl","endless","model","dataset","task-root","output"):
        s.add_argument("--"+k,type=Path,required=True)
    s.add_argument("--condition",choices=["baseline","rlsd","rlsd-centered","hindsight","hindsight-rlsd","hindsight-rlsd-signed"],required=True)
    for key,v in dict(gpus=1,tp=1,samples=4,epochs=1,batch_size=4,max_turns=4,max_generate_tokens=1024,max_input_tokens=4096,max_prompt_tokens=1024).items():
        s.add_argument("--"+key.replace("_","-"),type=int,default=v)
    s.add_argument("--critic-model",type=Path,help="approved frozen local safetensors checkpoint, on CPU")
    s.add_argument("--critic-max-input",type=int,default=4096)
    s.add_argument("--critic-max-output",type=int,default=768)
    s.add_argument("--teacher-context",choices=["matched","appended"],default="matched")
    s.add_argument("--seed",type=int,default=11)
    s.add_argument("--lam",type=float,default=.5);s.add_argument("--clip",type=float,default=.2)
    s.add_argument("--lambda-decay-steps", type=int, default=0,
                   help="pure rlsd only: one-based global batch at which lambda reaches zero (0: fixed)")
    choice=s.add_mutually_exclusive_group()
    choice.add_argument("--compose",action="store_true",help="compose Hydra config only, no training")
    choice.add_argument("--execute",action="store_true",help="run on an already authorized compatible Linux runtime")
    a=p.parse_args()
    if a.command=="prepare":return prepare(a.skyrl)
    if a.execute and (not sys.platform.startswith("linux") or os.environ.get("VLLM_ALLOW_INSECURE_SERIALIZATION","0") not in ("0","")):
        raise ValueError("GPU execution requires Linux and no insecure-serialization override")
    argv,env,out,report=plan(a)
    if a.compose:subprocess.run([*argv,"--cfg","job"],env=env,check=True)
    if a.execute:
        out.mkdir(parents=True,exist_ok=False)
        (out/"launch.json").write_text(json.dumps(report,indent=2)+"\n")
        subprocess.run(argv,env=env,check=True)
if __name__=="__main__":main()
