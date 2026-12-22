"""Install optional Docling in its own venv, reusing compatible main packages."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--warmup', action='store_true', help='使用公开合成PDF初始化本地解析模型')
    parser.add_argument('--venv', type=Path, default=ROOT / '.service/docling-venv')
    args = parser.parse_args()
    folder = args.venv.resolve()
    python = folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    environment = dict(os.environ, UV_CACHE_DIR=str(ROOT / '.service/uv-cache'),
        PIP_CACHE_DIR=str(ROOT / '.service/pip-cache'), HF_HOME=str(ROOT / '.service/models/huggingface'),
        TORCH_HOME=str(ROOT / '.service/models/torch'), XDG_CACHE_HOME=str(ROOT / '.service/models/cache'),
        HF_HUB_DISABLE_XET='1', UV_HTTP_TIMEOUT='120', UV_CONCURRENT_DOWNLOADS='8', PYTHONIOENCODING='utf-8')
    folder.parent.mkdir(exist_ok=True)
    if not python.is_file():
        venv.create(folder, with_pip=True)
    child_site = Path(subprocess.check_output([str(python), '-c',
        'import sysconfig; print(sysconfig.get_path("purelib"))'], text=True).strip())
    import sysconfig
    (child_site / 'rag_existing_packages.pth').write_text(sysconfig.get_path('purelib') + '\n', encoding='utf-8')
    # Conflicting parser-specific versions are installed ONLY in the child venv.
    constraints = ROOT / '.service/parser-base-constraints.txt'
    excluded = {'typer', 'huggingface-hub'}
    installed = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata['Name']
        canonical = name.lower().replace('_', '-')
        installed.setdefault(canonical, (name, dist.version))
    constraints.write_text('\n'.join(f'{name}=={version}' for key, (name, version) in sorted(installed.items())
                                    if key not in excluded) + '\n', encoding='utf-8')
    uv = shutil.which('uv')
    if not uv:
        candidate = Path(sys.base_prefix) / ('Scripts/uv.exe' if os.name == 'nt' else 'bin/uv')
        uv = str(candidate) if candidate.is_file() else None
    def run(command):
        subprocess.run([str(c) for c in command], cwd=ROOT, env=environment, check=True)
    if uv:
        lock = ROOT / '.service/parser-resolved.txt'
        # Resolve the actual CPU wheel's dependency graph, not PyPI's CUDA build.
        cpu_index = (['--extra-index-url', 'https://download.pytorch.org/whl/cpu',
                      '--index-strategy', 'unsafe-best-match']
                     if '+cpu' in installed.get('torch', ('', ''))[1] else [])
        run([uv, 'pip', 'compile', 'requirements-parser.txt', '--constraint', constraints,
             '--python', python, '--index-url', 'https://pypi.org/simple', *cpu_index,
             '--no-annotate', '--output-file', lock])
        from packaging.requirements import Requirement
        extras = []
        for line in lock.read_text(encoding='utf-8').splitlines():
            if not line or line.startswith(('#', ' ', '-')):
                continue
            requirement = Requirement(line)
            key = requirement.name.lower().replace('_', '-')
            if key not in installed or installed[key][1] not in requirement.specifier:
                extras.append(line)
        extra_file = ROOT / '.service/parser-extras.txt'
        extra_file.write_text('\n'.join(extras) + '\n', encoding='utf-8')
        run([uv, 'pip', 'install', '--python', python, '--no-deps', '--index-url', 'https://pypi.org/simple', '-r', extra_file])
    else:
        run([python, '-m', 'pip', 'install', '--constraint', constraints, '-r', 'requirements-parser.txt'])
    run([python, '-m', 'pip', 'check'])
    if args.warmup:
        run([python, 'evals/build_phase2_fixtures.py'])
        # Initial public model downloads are allowed more time than a worker job.
        output = ROOT / 'artifacts/phase2/parser-warmup.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open('w', encoding='utf-8') as file:
            subprocess.run([str(python), 'docling_bridge.py', 'evals/phase2/corpus/scanned.pdf', 'auto'],
                           cwd=ROOT, env=environment, stdout=file, check=True, timeout=1800)
    print('解析环境已安装；主服务环境未被替换。')


if __name__ == '__main__':
    main()
