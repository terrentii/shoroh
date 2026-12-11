# Системные библиотеки: portaudio — для sounddevice; libstdc++ и zlib — для колёс pip (numpy, scipy, torch);
# остальное — для окна flet (готовый клиент Flutter/GTK).
# Общий список для shell.nix и для установки приложения (desktop/install.sh).
# Из меню GNOME FHS-заглушки /lib не видно: всё, что клиент и колёса pip брали оттуда, перечислено явно.
{ pkgs ? import <nixpkgs> {} }:
with pkgs; [ portaudio stdenv.cc.cc zlib gtk3 glib pango cairo gdk-pixbuf harfbuzz at-spi2-core libsecret libepoxy libGL fontconfig ]
