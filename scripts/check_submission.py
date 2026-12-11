"""Heuristic release check, not a privacy guarantee. Run from repository root."""
from pathlib import Path
import subprocess
import sys
import re

ROOT=Path(__file__).resolve().parents[1]
BAD_SUFFIX={'.gguf','.safetensors','.onnx','.pem','.p12','.pfx','.key'}
BAD_DIR={'.venv','venv','__pycache__','.pytest_cache','.git'}
TEXT_SUFFIX={'.py','.md','.json','.jsonl','.toml','.ps1','.txt','.yml','.yaml','.sh','.ini'}
SECRET_PATTERNS=[
    ('private key block', re.compile(r'-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----')),
    ('AWS access key shape', re.compile(r'AKIA[0-9A-Z]{16}')),
    ('GitHub token shape', re.compile(r'gh[pousr]_[A-Za-z0-9_]{20,}')),
    ('Hugging Face token shape', re.compile(r'hf_[A-Za-z0-9]{30,}')),
]

def main():
    proc=subprocess.run(['git','ls-files','--cached'],cwd=ROOT,text=True,capture_output=True,check=False) if (ROOT/'.git').exists() else None
    if proc and proc.returncode==0:
        files=[ROOT/p for p in proc.stdout.splitlines() if p.strip()]
        mode='git index'
    else:
        files=[p for p in ROOT.rglob('*') if p.is_file() and not any(x in BAD_DIR for x in p.relative_to(ROOT).parts)]
        mode='working tree (not git index)'
    issues=[]
    for p in files:
        rel=p.relative_to(ROOT)
        if any(x in BAD_DIR for x in rel.parts) or p.suffix.lower() in BAD_SUFFIX or p.name.lower().startswith('.env'):
            issues.append((str(rel),'risky filename / location'))
        if 'results' in rel.parts and p.name!='.gitkeep':
            issues.append((str(rel),'generated or audit output should not be committed'))
        if p.is_file() and p.stat().st_size>10_000_000:
            issues.append((str(rel),'file larger than 10 MB; review'))
        if p.is_file() and p.suffix.lower() in TEXT_SUFFIX and p.stat().st_size<1_000_000:
            t=p.read_text(encoding='utf-8',errors='replace')
            for name,pattern in SECRET_PATTERNS:
                if pattern.search(t): issues.append((str(rel),f'possible {name}; inspect manually'))
    print(f'Checked {len(files)} files from {mode}.')
    if issues:
        for rel,why in issues: print(f'WARNING: {rel}: {why}')
        return 1
    print('No flagged files. MANUAL privacy and licensing review remains mandatory.')
    return 0

if __name__=='__main__': sys.exit(main())
