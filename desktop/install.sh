#!/usr/bin/env bash
# Ставит «Шорох» как обычное приложение GNOME: значок в меню, запуск без терминала и nix-shell.
#   desktop/install.sh            — установить или обновить
#   desktop/install.sh --удалить  — убрать
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
LIBS="$DATA/shoroh/libs"
LAUNCHER="$HOME/.local/bin/shoroh"
DESKTOP_FILE="$DATA/applications/shoroh.desktop"
ICON="$DATA/icons/hicolor/scalable/apps/shoroh.svg"

if [[ "${1:-}" == "--удалить" ]]; then
    rm -f "$LAUNCHER" "$DESKTOP_FILE" "$ICON" "$LIBS"
    rmdir "$DATA/shoroh" 2>/dev/null || true
    update-desktop-database "$DATA/applications" 2>/dev/null || true
    echo "«Шорох» удалён"
    exit 0
fi

[[ -x "$PROJECT/.venv/bin/python" ]] || { echo "нет .venv: сначала python -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2; exit 1; }

# Библиотеки окна и звука — одна папка в /nix/store; символическая ссылка -o делает её GC-корнем,
# поэтому nix-collect-garbage её не удалит.
mkdir -p "$DATA/shoroh"
nix-build -E "let pkgs = import <nixpkgs> {}; in pkgs.symlinkJoin {
    name = \"shoroh-libs\";
    paths = map pkgs.lib.getLib (import $PROJECT/desktop/libs.nix { inherit pkgs; });
  }" -o "$LIBS" > /dev/null

mkdir -p "$(dirname "$LAUNCHER")" "$(dirname "$DESKTOP_FILE")" "$(dirname "$ICON")" "${XDG_STATE_HOME:-$HOME/.local/state}"
# .venv/bin/python — ссылка на /usr/bin/python3, а он на NixOS зависит от PATH запустившего (из меню может не найтись),
# поэтому запоминаем настоящий интерпретатор и подключаем пакеты из .venv через PYTHONPATH
PY="$(readlink -f "$PROJECT/.venv/bin/python")"
SITE="$(echo "$PROJECT"/.venv/lib/python*/site-packages)"
cat > "$LAUNCHER" <<EOF
#!/usr/bin/env bash
# создано desktop/install.sh — запуск «Шороха» без nix-shell
export LD_LIBRARY_PATH="$LIBS/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export PYTHONPATH="$SITE"
export FLET_APP_ID=shoroh   # окно получает app_id «shoroh» и связывается с shoroh.desktop (своя иконка в доке)
cd "$PROJECT"
exec "$PY" app.py "\$@" >> "\${XDG_STATE_HOME:-\$HOME/.local/state}/shoroh.log" 2>&1
EOF
chmod +x "$LAUNCHER"

install -m 644 "$PROJECT/desktop/shoroh.svg" "$ICON"
cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Шорох
Comment=Текст, который звучит как тишина
Exec=$LAUNCHER
Icon=shoroh
Terminal=false
Categories=Utility;Network;AudioVideo;
Keywords=шорох;шум;звук;передача;shoroh;
StartupWMClass=shoroh
EOF

update-desktop-database "$DATA/applications" 2>/dev/null || true
gtk-update-icon-cache -q -t "$DATA/icons/hicolor" 2>/dev/null || true
echo "«Шорох» установлен: ищите в меню приложений. Запуск из терминала — shoroh, журнал — ~/.local/state/shoroh.log"
