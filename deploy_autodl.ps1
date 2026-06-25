param(
  [string]$HostAlias = "autodl-delay",
  [int]$Port = 7860,
  [string]$RemoteDir = "/root/autodl-tmp/LEAP_research_web_app",
  [string]$RemotePython = "/root/miniconda3/bin/python"
)

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$PackagePath = Join-Path (Split-Path -Parent $ProjectRoot) "leap_research_web_app_package.zip"
$RemotePackage = "/tmp/leap_research_web_app_package.zip"

if (Test-Path $PackagePath) {
  Remove-Item -LiteralPath $PackagePath -Force
}

Write-Host "Checking SSH connectivity to $HostAlias ..."
ssh -o ConnectTimeout=10 $HostAlias "echo LEAP_SSH_OK"

$env:LEAP_PROJECT_ROOT = $ProjectRoot
$env:LEAP_PACKAGE_PATH = $PackagePath
@'
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(os.environ["LEAP_PROJECT_ROOT"])
package_path = Path(os.environ["LEAP_PACKAGE_PATH"])
exclude_dirs = {"__pycache__", ".git"}

with ZipFile(package_path, "w", ZIP_DEFLATED) as zf:
    for path in root.rglob("*"):
        if any(part in exclude_dirs for part in path.parts):
            continue
        if path == package_path:
            continue
        if path.is_file():
            zf.write(path, path.relative_to(root).as_posix())
print(package_path)
'@ | python -

ssh $HostAlias "mkdir -p '$RemoteDir'"
scp "$PackagePath" "${HostAlias}:$RemotePackage"
ssh $HostAlias "$RemotePython - <<'PY'
from pathlib import Path
from zipfile import ZipFile
remote_dir = Path('$RemoteDir')
remote_dir.mkdir(parents=True, exist_ok=True)
with ZipFile('$RemotePackage') as zf:
    zf.extractall(remote_dir)
print('LEAP_WEB_APP_EXTRACTED', remote_dir)
PY
cd '$RemoteDir'
$RemotePython -m pip install -r requirements.txt
if [ -f leap_web_app.pid ]; then
  oldpid=`cat leap_web_app.pid || true`
  if [ -n `"`$oldpid`" ]; then kill `"`$oldpid`" 2>/dev/null || true; fi
fi
nohup $RemotePython app.py > leap_web_app.log 2>&1 & echo `$! > leap_web_app.pid
sleep 3
$RemotePython - <<'PY'
import urllib.request
url = 'http://127.0.0.1:$Port/api/state'
with urllib.request.urlopen(url, timeout=10) as r:
    assert r.status == 200
print('LEAP_WEB_APP_STARTED:$Port')
PY"
