"""
Agent 3: SchemaInspectorAgent — qwen2.5-coder:14b
Downloads dataset, handles ZIP/TSV/encoding, runs comprehensive probe.
"""
import os, json, subprocess, sys, zipfile, urllib.request, ssl, glob
from agents.base_agent import BaseAgent, QWEN_CODER
from models.dataset_schema import DatasetSchema

class SchemaInspectorAgent(BaseAgent):
    agent_name = "SchemaInspectorAgent"
    model = QWEN_CODER
    system_prompt = "You are an expert Data Schema Inspector. Generate Python scripts to probe CSV datasets."

    def inspect(self, dataset_info: dict, output_dir: str = "outputs",
                target_column_hint: str = "",
                kaggle_json_path: str = None) -> DatasetSchema:
        os.makedirs(output_dir, exist_ok=True)
        dataset_path = os.path.join(output_dir, "dataset.csv")
        download_url = dataset_info.get('download_url', dataset_info.get('url', ''))
        if download_url and not os.path.exists(dataset_path):
            print(f"  [SchemaInspector] Downloading from {download_url[:80]}...")
            try:
                self._download(download_url, dataset_path, kaggle_json_path=kaggle_json_path)
            except Exception as e:
                return DatasetSchema(is_valid=False, validation_errors=[f"Download failed: {e}"])
        if not os.path.exists(dataset_path):
            return DatasetSchema(is_valid=False, validation_errors=["Dataset file not found"])
        dataset_path = self._handle_format(dataset_path, output_dir)
        if not os.path.exists(dataset_path):
            return DatasetSchema(is_valid=False, validation_errors=["Dataset removed (HTML error page)"])
        return self._run_probe(dataset_path, target_column_hint)

    def _download(self, url, dest, kaggle_json_path=None):
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        req = urllib.request.Request(url)
        req.add_header('User-Agent', 'Mozilla/5.0')
        # Add Kaggle auth if downloading from Kaggle API
        if 'kaggle.com/api/' in url:
            creds = self._load_kaggle_creds(kaggle_json_path)
            if creds:
                import base64
                token = base64.b64encode(f"{creds[0]}:{creds[1]}".encode()).decode()
                req.add_header('Authorization', f'Basic {token}')
        resp = urllib.request.urlopen(req, timeout=120, context=ctx)
        try:
            with open(dest, 'wb') as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk: break
                    f.write(chunk)
        finally:
            resp.close()

    def _load_kaggle_creds(self, kaggle_json_path=None):
        """Load Kaggle credentials. Returns (username, key) or None."""
        search_paths = []
        if kaggle_json_path:
            search_paths.append(kaggle_json_path)
        search_paths.extend([
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'kaggle.json'),
            os.path.join(os.path.expanduser('~'), '.kaggle', 'kaggle.json'),
        ])
        for p in search_paths:
            if os.path.exists(p):
                try:
                    with open(p, 'r') as f:
                        data = json.load(f)
                    if data.get('username') and data.get('key'):
                        return (data['username'], data['key'])
                except Exception:
                    continue
        return None

    def _handle_format(self, path, output_dir):
        with open(path, 'rb') as f:
            magic = f.read(4)
        if magic[:2] == b'PK':
            try:
                extracted_name = None
                fallback_best = None
                with zipfile.ZipFile(path, 'r') as zf:
                    csvs = [n for n in zf.namelist() if n.lower().endswith('.csv')]
                    if csvs:
                        largest = max(csvs, key=lambda n: zf.getinfo(n).file_size)
                        zf.extract(largest, output_dir)
                        extracted_name = largest
                    else:
                        zf.extractall(output_dir)
                        files = [fp for fp in glob.glob(os.path.join(output_dir, "**/*"), recursive=True) if os.path.isfile(fp) and not fp.endswith('.zip')]
                        if files:
                            fallback_best = max(files, key=os.path.getsize)
                # ZipFile is now closed — safe to remove/rename on Windows
                if extracted_name:
                    import gc; gc.collect()   # nudge Windows to release handles
                    import time; time.sleep(0.1)
                    os.remove(path)
                    os.rename(os.path.join(output_dir, extracted_name), path)
                elif fallback_best:
                    import gc; gc.collect()
                    import time; time.sleep(0.1)
                    os.remove(path)
                    os.rename(fallback_best, path)
            except zipfile.BadZipFile:
                pass
        elif magic[:1] == b'<':
            os.remove(path)
        return path

    def _run_probe(self, dataset_path, target_hint=""):
        dataset_path = os.path.abspath(dataset_path)
        safe_path = dataset_path.replace("\\", "\\\\")
        probe_code = self._build_probe_code(safe_path, target_hint)
        probe_dir = os.path.dirname(dataset_path)
        probe_file = os.path.join(probe_dir, "_schema_probe.py")
        try:
            with open(probe_file, "w", encoding="utf-8") as f:
                f.write(probe_code)
            result = subprocess.run([sys.executable, probe_file], capture_output=True, text=True, timeout=60, cwd=probe_dir)
            if os.path.exists(probe_file): os.remove(probe_file)
            if result.stdout.strip():
                for line in reversed(result.stdout.strip().split('\n')):
                    try:
                        data = json.loads(line)
                        if data.get("error"):
                            return DatasetSchema(is_valid=False, validation_errors=[data["error"]])
                        return DatasetSchema.from_dict(data)
                    except json.JSONDecodeError:
                        continue
            return DatasetSchema(is_valid=False, validation_errors=[f"Probe failed: {result.stderr[:500]}"])
        except Exception as e:
            if os.path.exists(probe_file): os.remove(probe_file)
            return DatasetSchema(is_valid=False, validation_errors=[str(e)])

    def _build_probe_code(self, safe_path, target_hint):
        return f'''import pandas as pd, json, sys
try:
    with open("{safe_path}", "rb") as f:
        fb = f.read(4096)
    enc = "utf-8"
    try: fb.decode("utf-8")
    except: enc = "latin-1"
    fl = fb.decode(enc, errors="replace").split("\\n")[:3]
    sep = ","
    if fl:
        l = fl[0]
        counts = {{"\\t": l.count("\\t"), ",": l.count(","), ";": l.count(";"), "|": l.count("|")}}
        sep = max(counts, key=counts.get) if max(counts.values()) > 0 else ","
    has_hdr = True
    if fl:
        parts = fl[0].split(sep)
        if all(p.strip().replace(".","").replace("-","").isdigit() for p in parts if p.strip()) and len(parts)>1:
            has_hdr = False
    df = pd.read_csv("{safe_path}", encoding=enc, sep=sep, on_bad_lines="skip", nrows=500, header=0 if has_hdr else None)
    try:
        with open("{safe_path}", "r", encoding=enc, errors="replace") as fh:
            total = sum(1 for _ in fh) - (1 if has_hdr else 0)
    except: total = len(df)
    cols = list(df.columns)
    dtypes = {{c: str(df[c].dtype) for c in cols}}
    nulls = {{c: int(df[c].isnull().sum()) for c in cols}}
    null_pct = {{c: round(float(df[c].isnull().sum())/max(len(df),1)*100,2) for c in cols}}
    uniq = {{c: int(df[c].nunique()) for c in cols}}
    num_cols = [c for c in cols if df[c].dtype in ["int64","float64","int32","float32"]]
    id_cols, txt_cols, ts_cols, hi_cats, lo_cats, const_cols = [],[],[],[],[],[]
    val_dist = {{}}
    for c in cols:
        nu, nr = uniq[c], len(df)
        if nu <= 1: const_cols.append(c); continue
        if nu == nr or (any(p in c.lower() for p in ["id","index","idx","_id"]) and nu > nr*0.8): id_cols.append(c); continue
        if df[c].dtype == "object":
            al = df[c].dropna().astype(str).str.len().mean()
            if al > 50: txt_cols.append(c); continue
            sv = df[c].dropna().head(5).tolist()
            try: pd.to_datetime(sv); ts_cols.append(c); continue
            except: pass
        if df[c].dtype == "object" or (df[c].dtype in ["int64","int32"] and nu < 20):
            if nu > 50: hi_cats.append(c)
            else: lo_cats.append(c)
            val_dist[c] = {{str(k): int(v) for k,v in df[c].value_counts().head(5).items()}}
    target = "{target_hint}"
    if target and target not in cols: target = ""
    if not target:
        for n in ["label","target","class","y","output","Label","Target","Class","Survived","diagnosis","species","category"]:
            if n in cols: target = n; break
    if not target:
        cands = [(c, uniq.get(c,9999)) for c in cols if c not in id_cols and c not in const_cols]
        if cands:
            cands.sort(key=lambda x: x[1])
            target = cands[0][0]
    print(json.dumps({{"columns":cols,"dtypes":dtypes,"rows_sampled":len(df),"total_rows":total,"null_counts":nulls,"null_percentages":null_pct,"unique_counts":uniq,"target_column":target,"suspected_id_columns":id_cols,"suspected_text_columns":txt_cols,"timestamp_columns":ts_cols,"high_cardinality_categoricals":hi_cats,"low_cardinality_categoricals":lo_cats,"numeric_columns":num_cols,"constant_columns":const_cols,"value_distributions":val_dist,"file_format":"tsv" if sep=="\\t" else "csv","has_headers":has_hdr,"separator":sep,"encoding":enc,"is_valid":True,"validation_errors":[]}}))
except Exception as e:
    print(json.dumps({{"error":str(e),"is_valid":False}}))
'''
