# Системные библиотеки: portaudio — для sounddevice, остальное — для окна flet (готовый клиент Flutter/GTK).
# Общий список для shell.nix и для установки приложения (desktop/install.sh).
{ pkgs ? import <nixpkgs> {} }:
with pkgs; [ portaudio gtk3 at-spi2-core libsecret libepoxy libGL fontconfig ]
