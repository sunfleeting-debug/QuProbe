"""SWE-agent 1.1.0 lacks the registry CLI flag. Load the same file in-process."""
import json
import os
import sys
import shutil
import sweagent
import yaml
from pathlib import Path
import litellm
from sweagent.run.run import main

if __name__ == "__main__":
    registry = json.loads(Path(sys.argv.pop(1)).read_text(encoding="utf8"))
    litellm.register_model(registry)
    local_image = sys.argv[sys.argv.index("--env.deployment.image") + 1].endswith(":swe")
    job = os.environ.pop("QUPROBE_SWE_JOB", None)
    if local_image or job:
        idx = sys.argv.index("--config") + 1
        config = yaml.safe_load(Path(sys.argv[idx]).read_text(encoding="utf8"))
        stage = Path(sys.argv[sys.argv.index("--output_dir")+1]).parent
        if job:
            deployment = config.setdefault("env", {}).setdefault("deployment", {})
            deployment.setdefault("docker_args", []).append(f"--label=quprobe.swe={job}")
        for bundle in (config["agent"]["tools"]["bundles"] if local_image else []):
            source = Path(sweagent.__file__).resolve().parents[1] / bundle["path"]
            copy = stage / source.name
            shutil.copytree(source, copy, ignore=shutil.ignore_patterns("__pycache__"))
            for file in copy.rglob("*"):
                if file.is_file() and b"\0" not in (data := file.read_bytes()):
                    file.write_bytes(data.replace(b"\r\n", b"\n"))
            bundle["path"] = copy.as_posix()
            if source.name == "edit_anthropic":
                (copy / "install.sh").write_bytes(b"python3.11 -c 'import tree_sitter_languages'\n")
                editor = copy / "bin/str_replace_editor"
                editor.write_bytes(editor.read_text(encoding="utf8").replace(
                    "#!/usr/bin/env python3\n", "#!/usr/local/bin/python3.11\n", 1).encode())
        local = stage / "local_swe.yaml"
        local.write_text(yaml.safe_dump(config), encoding="utf8")
        sys.argv[idx] = str(local)
    main()

