from pathlib import Path
import hashlib,json
expected=json.loads(Path('reports/scientific_audit_v5/dependency_reuse_manifest.json').read_text())['immutable_historical_hashes']
counts={'exact_raw':0,'equal_after_crlf_diagnostic':0,'unmatched':0}
for rel,h in expected.items():
 b=Path(rel).read_bytes()
 sha=lambda x:hashlib.sha256(x).hexdigest()
 if sha(b)==h: counts['exact_raw']+=1
 elif sha(b.replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))==h: counts['equal_after_crlf_diagnostic']+=1
 else: counts['unmatched']+=1
print(json.dumps(counts))
