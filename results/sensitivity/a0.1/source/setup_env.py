"""Create the Python 3.12 environment and install the pinned dependencies."""
from pathlib import Path
import subprocess
import sys
import venv


def main():
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(
            "Python 3.12 is required; this interpreter is {}.{}. "
            "Run python3.12 setup_env.py. Upgrading pip alone will not fix this."
            .format(*sys.version_info[:2]))
    root = Path(__file__).resolve().parent
    environment = root / '.venv'
    python = environment / ('Scripts/python.exe' if sys.platform == 'win32' else 'bin/python')
    if environment.exists():
        if not python.exists():
            raise SystemExit('Existing .venv is incomplete; move it aside before running setup.')
        subprocess.run([str(python), '-c',
            'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else '
            '"Existing .venv uses the wrong Python; move it aside before running setup.")'], check=True)
    else:
        venv.EnvBuilder(with_pip=True).create(environment)
    subprocess.run([str(python), '-m', 'pip', 'install', '--upgrade', 'pip'], check=True)
    subprocess.run([str(python), '-m', 'pip', 'install', '--only-binary=:all:',
                    '-r', str(root / 'requirements.txt')], check=True)
    subprocess.run([str(python), '-m', 'pip', 'check'], check=True)


if __name__ == '__main__':
    main()
