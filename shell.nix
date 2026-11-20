{ pkgs ? import <nixpkgs> {} }:
let
  libs = import ./desktop/libs.nix { inherit pkgs; };
in
pkgs.mkShell {
  packages = libs;
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath libs;
  shellHook = "source .venv/bin/activate";
}
