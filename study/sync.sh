#!/usr/bin/env bash
# First sync includes only the reviewed project setup. Later runs retry pending pushes.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $(git branch --show-current) == main ]] || { echo '需要在 main 分支运行'; exit 1; }
case "$(git remote get-url --push origin)" in
 https://github.com/mobanche7634/DEEP-LEARNING.git|git@github.com:mobanche7634/DEEP-LEARNING.git) ;;
 *) echo '请检查 origin 推送地址'; exit 1;;
esac
if ! git cat-file -e HEAD:study/sync.sh 2>/dev/null; then
  files=(.gitignore AGENTS.md study/{LOG,MOVE,PLAN,STATE}.md study/backup.py study/sync.sh testsingle.py)
  git add -- "${files[@]}"
  git commit --only -m 'Configure guided deployment training and progress tracking' -- "${files[@]}"
fi
git push origin main:main
[[ $(git rev-parse HEAD) == $(git ls-remote origin refs/heads/main | cut -f1) ]]
echo "已同步 $(git rev-parse --short HEAD)"
