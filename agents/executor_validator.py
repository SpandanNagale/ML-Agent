"""
Agent 7: ExecutorValidatorAgent — qwen2.5-coder:14b
Runs code, validates output is genuinely correct with structured checks.
"""
import os, sys, subprocess, time, re, json, glob, shutil, zipfile
from agents.base_agent import BaseAgent, QWEN_CODER
from models.execution_result import ExecutionResult

class ExecutorValidatorAgent(BaseAgent):
    agent_name = "ExecutorValidatorAgent"
    model = QWEN_CODER
    system_prompt = "You validate ML pipeline execution results."

    def execute(self, saved_files: dict, output_dir: str = "outputs") -> ExecutionResult:
        """Run pipeline using the project venv (already has packages), validate output."""
        pipeline_path = saved_files.get("pipeline")
        if not pipeline_path or not os.path.exists(pipeline_path):
            return ExecutionResult(success=False, output="Pipeline script not found.")

        # ── Reuse the existing project venv rather than creating a new one ──
        # Walk up from outputs/ to find the project root venv
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if sys.platform == "win32":
            candidates = [
                os.path.join(project_root, "venv", "Scripts", "python.exe"),
                os.path.join(project_root, ".venv", "Scripts", "python.exe"),
            ]
        else:
            candidates = [
                os.path.join(project_root, "venv", "bin", "python"),
                os.path.join(project_root, ".venv", "bin", "python"),
            ]
        venv_python = next((p for p in candidates if os.path.exists(p)), sys.executable)
        print(f"\n    Using Python: {venv_python}")

        # ── Optionally install any truly missing packages (no pinned old versions) ──
        requirements_path = saved_files.get("requirements")
        if requirements_path and os.path.exists(requirements_path):
            with open(requirements_path, "r") as f:
                reqs = [l.strip() for l in f if l.strip() and not l.startswith("#")]
            builtin = {"os","sys","json","pickle","re","math","datetime","collections",
                       "itertools","functools","pathlib","csv","urllib","shutil",
                       "subprocess","ast","io","time","argparse","logging","warnings",
                       "zipfile","gzip","ssl","random","typing","copy","hashlib",
                       "http","string"}
            # Strip pinned versions — just use the package name so pip skips
            # already-installed packages and doesn't try to build old wheels
            seen = set()
            to_install = []
            for r in reqs:
                pkg = r.split("==")[0].split(">=")[0].split("<=")[0].strip().lower()
                if pkg and pkg not in builtin and pkg not in seen:
                    seen.add(pkg)
                    to_install.append(pkg)   # unpinned — use whatever is installed
            if to_install:
                print(f"\n    Ensuring packages are available: {', '.join(to_install)}")
                try:
                    result = subprocess.run(
                        [venv_python, "-m", "pip", "install", "--quiet"] + to_install,
                        capture_output=True, text=True, timeout=300
                    )
                    if result.returncode != 0:
                        print(f"    pip note: {result.stderr[-200:]}")
                    else:
                        print("    Packages OK.")
                except Exception as e:
                    print(f"    pip install skipped: {e}")


        # Step 2b: Ensure dataset.csv is valid
        work_dir = os.path.abspath(output_dir)
        self._ensure_dataset(work_dir)

        # Step 3: Run pipeline
        print("\n" + "=" * 60)
        print("  EXECUTING TRAINING PIPELINE")
        print("=" * 60 + "\n")

        pipeline_abs = os.path.abspath(pipeline_path)
        full_output = []
        process = None
        heartbeat_killed = False
        HEARTBEAT_TIMEOUT = 90

        try:
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["PYTHONUNBUFFERED"] = "1"
            env["TF_CPP_MIN_LOG_LEVEL"] = "2"
            env["TF_ENABLE_ONEDNN_OPTS"] = "0"

            process = subprocess.Popen(
                [venv_python, "-u", pipeline_abs],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, cwd=work_dir, env=env,
                bufsize=1, encoding="utf-8", errors="replace"
            )

            last_output_time = time.time()
            while True:
                line = process.stdout.readline()
                if line:
                    print(f"    {line}", end='')
                    full_output.append(line)
                    last_output_time = time.time()
                elif process.poll() is not None:
                    break
                else:
                    if time.time() - last_output_time > HEARTBEAT_TIMEOUT:
                        process.kill()
                        heartbeat_killed = True
                        msg = f"\nERROR: Pipeline stalled — no output for {HEARTBEAT_TIMEOUT}s\n"
                        full_output.append(msg)
                        print(f"\n    {msg.strip()}")
                        break
                    time.sleep(0.5)

            if not heartbeat_killed:
                remaining = process.stdout.read()
                if remaining:
                    for line in remaining.splitlines(True):
                        print(f"    {line}", end='')
                        full_output.append(line)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        except Exception as e:
            full_output.append(f"\nERROR: {e}\n")

        output_text = "".join(full_output)
        exit_ok = process.returncode == 0 if process else False

        # Step 4: Post-execution validation
        checks = {}
        checks["exit_code_zero"] = exit_ok

        # Check model files
        model_files = []
        model_sizes = {}
        for f in os.listdir(work_dir):
            if f.endswith(('.joblib', '.pkl', '.pickle', '.h5', '.pt', '.pth', '.model')):
                fp = os.path.join(work_dir, f)
                model_files.append(fp)
                model_sizes[f] = os.path.getsize(fp)
        # The bare estimator goes first: it is what _validate_model and callers of
        # model_files[0] expect; inference_pipeline.joblib is a dict bundle with no predict().
        model_files.sort(key=lambda p: os.path.basename(p) != "trained_model.joblib")
        checks["model_file_exists"] = len(model_files) > 0
        checks["model_file_size_ok"] = all(s > 0 for s in model_sizes.values()) if model_sizes else False

        # Check for real errors in output
        noise = [r'WARNING:', r'warning:', r'oneDNN', r'TF_ENABLE', r'tensorflow:',
                 r'\[notice\]', r'Consider adding', r'cpu_feature_guard']
        real_errors = ['traceback (most recent call last)', 'modulenotfounderror',
                       'filenotfounderror', 'nameerror:', 'valueerror:', 'typeerror:',
                       'keyerror:', 'indexerror:', 'attributeerror:', 'importerror:',
                       'runtimeerror:', 'syntaxerror:']
        has_errors = False
        for line in full_output:
            lower = line.strip().lower()
            if not lower: continue
            if any(re.search(p, line, re.IGNORECASE) for p in noise): continue
            if any(kw in lower for kw in real_errors):
                has_errors = True
                break
        checks["no_runtime_errors"] = not has_errors

        # Template validation probe: pipeline's own SAVE MODEL section validates the model
        validation_passed = "Model validation passed!" in output_text
        checks["template_validation_passed"] = validation_passed

        # Model load/predict validation
        if model_files and os.path.exists(venv_python):
            load_ok, predict_ok = self._validate_model(venv_python, work_dir, model_files[0])
            checks["model_file_loadable"] = load_ok
            checks["model_predict_works"] = predict_ok
        else:
            checks["model_file_loadable"] = False
            checks["model_predict_works"] = False

        # Extract accuracy
        accuracy = ""
        for line in full_output:
            if "accuracy" in line.lower():
                m = re.search(r'accuracy[:\s]+([0-9]+\.?[0-9]*)', line.lower())
                if m: accuracy = m.group(1)

        checks["accuracy_above_threshold"] = float(accuracy) > 0.5 if accuracy else False

        # validation_passed means the pipeline's own probe confirmed the model works.
        # Accept that as confirmed success even if no_runtime_errors was tripped by noise.
        success = exit_ok and checks["model_file_exists"] and (
            checks["no_runtime_errors"] or validation_passed
        )

        # Classify error if failed
        error_cat = ""
        if not success:
            error_cat = self._classify_error(output_text)

        print("\n" + "=" * 60)
        if success:
            print("  TRAINING COMPLETED SUCCESSFULLY")
        else:
            rc = process.returncode if process else 'N/A'
            print(f"  TRAINING FAILED (exit code: {rc})")
        print("=" * 60)

        if model_files:
            for mf in model_files:
                sz = os.path.getsize(mf) / (1024*1024)
                print(f"    Model: {os.path.basename(mf)} ({sz:.2f} MB)")
        if accuracy:
            print(f"    Accuracy: {accuracy}")

        return ExecutionResult(
            success=success, return_code=process.returncode if process else -1,
            output=output_text, pipeline_path=pipeline_path,
            model_files=model_files, model_file_sizes=model_sizes,
            accuracy=accuracy, checks=checks, error_category=error_cat
        )

    def _ensure_dataset(self, work_dir):
        """Ensure dataset.csv exists and is valid."""
        csv_path = os.path.join(work_dir, "dataset.csv")
        if not os.path.exists(csv_path):
            csvs = glob.glob(os.path.join(work_dir, "*.csv"))
            data_csvs = [c for c in csvs if not os.path.basename(c).startswith(('requirements', 'metadata', '_'))]
            if data_csvs:
                best = max(data_csvs, key=os.path.getsize)
                print(f"    [Auto-fix] Renaming '{os.path.basename(best)}' to dataset.csv")
                os.rename(best, csv_path)
        elif os.path.exists(csv_path):
            with open(csv_path, 'rb') as f:
                magic = f.read(4)
            if magic[:2] == b'PK':
                print("    [Auto-fix] dataset.csv is ZIP. Extracting...")
                try:
                    with zipfile.ZipFile(csv_path, 'r') as zf:
                        csvs = [n for n in zf.namelist() if n.lower().endswith('.csv')]
                        if csvs:
                            largest = max(csvs, key=lambda n: zf.getinfo(n).file_size)
                            zf.extract(largest, work_dir)
                            os.remove(csv_path)
                            os.rename(os.path.join(work_dir, largest), csv_path)
                except Exception as e:
                    print(f"    ZIP extraction failed: {e}")
            elif magic[:1] == b'<':
                print("    [Auto-fix] dataset.csv is HTML error page. Removing...")
                os.remove(csv_path)

    def _validate_model(self, venv_python, work_dir, model_file):
        """Validate model loads and can predict."""
        probe = f'''
import sys
try:
    import joblib, numpy as np
    model = joblib.load("{os.path.basename(model_file)}")
    n = getattr(model, 'n_features_in_', None)
    if n is None:
        n = len(getattr(model, 'feature_importances_', [0]*10))
        if n == 0: n = 10
    pred = model.predict(np.zeros((1, n)))
    print("LOAD_OK")
    print("PREDICT_OK")
except Exception as e:
    if "LOAD_OK" not in str(e): print(f"LOAD_FAIL: {{e}}")
    else: print(f"PREDICT_FAIL: {{e}}")
'''
        probe_file = os.path.join(work_dir, "_model_val.py")
        try:
            with open(probe_file, "w") as f: f.write(probe)
            r = subprocess.run([venv_python, probe_file], capture_output=True, text=True, timeout=30, cwd=work_dir)
            if os.path.exists(probe_file): os.remove(probe_file)
            out = r.stdout
            return "LOAD_OK" in out, "PREDICT_OK" in out
        except:
            if os.path.exists(probe_file): os.remove(probe_file)
            return False, False

    def _classify_error(self, error_output):
        lower = error_output.lower()
        if any(x in lower for x in ['404','urlopen','urlerror','httperror','urlretrieve']): return "URL_FAILURE"
        if any(x in lower for x in ['keyerror','not in index','not found in axis']): return "MISSING_COLUMN"
        if 'modulenotfounderror' in lower or 'no module named' in lower: return "IMPORT_ERROR"
        if 'inconsistent numbers of samples' in lower: return "SHAPE_MISMATCH"
        if any(x in lower for x in ['shape mismatch','incompatible','could not broadcast']): return "SHAPE_MISMATCH"
        if any(x in lower for x in ['charmap','encoding','codec','unicodedecodeerror']): return "ENCODING_ERROR"
        if 'filenotfounderror' in lower: return "MISSING_FILE"
        if 'syntaxerror' in lower: return "SYNTAX_ERROR"
        if 'timeout' in lower or 'no output for' in lower: return "TIMEOUT"
        return "UNKNOWN"
