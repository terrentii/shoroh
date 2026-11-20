{ pkgs ? import <nixpkgs> {} }:
let
  # portaudio — для sounddevice; остальное — для окна flet (готовый клиент Flutter/GTK)
  libs = with pkgs; [ portaudio gtk3 at-spi2-core libsecret libepoxy libGL fontconfig ];
in
pkgs.mkShell {
  packages = libs;
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath libs;
  shellHook = "source .venv/bin/activate";
}
