#!/bin/zsh
set -e
cd "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
if [[ ! -x .venv/bin/python ]]; then
  echo 'محیط پایتون پروژه پیدا نشد. راهنمای نصب README.md را ببینید.'
  exit 1
fi
exec .venv/bin/python web_app.py --open --port 8773
