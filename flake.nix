{
  description = "How few denoising steps OpenFold3 needs to rank a congeneric ligand series";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config.allowUnfree = true;
      };

      # Libraries the pip-installed wheels (torch, rdkit, biotite, ...) need to
      # dlopen at runtime. They are not Nix packages, so they look for these in
      # LD_LIBRARY_PATH.
      libList = [
        pkgs.stdenv.cc.cc.lib
        pkgs.zlib
        pkgs.libGL
        pkgs.glib
        pkgs.libx11
        pkgs.libxext
        pkgs.libxrender
        pkgs.libxcrypt-legacy
        # Needed only by scorers/aqaffinity, which pins openfold3 0.3.1 and so
        # gets rdkit 2025.9.x. That rdkit does NOT vendor libexpat the way
        # 2026.9.x does, and `from rdkit.Chem.Draw import rdMolDraw2D` dies
        # with `ImportError: libexpat.so.1`. Harmless for the 0.5.1 env.
        pkgs.expat
      ];
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        NIX_LD = "${pkgs.stdenv.cc.bintools.dynamicLinker}";
        NIX_LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath libList;

        packages = [
          pkgs.python312
          pkgs.uv
          pkgs.git
          pkgs.gcc
          pkgs.awscli2
        ]
        ++ libList;

        shellHook = ''
          # Two NixOS-specific fixes, both load-bearing: libcuda.so.1 must come
          # from the host driver (a nixpkgs CUDA stub gives
          # CUDA_ERROR_STUB_LIBRARY at cuInit), and Triton must be told where it
          # is, because it otherwise looks for it via /sbin/ldconfig, which
          # NixOS does not have. Everything else CUDA-side ships in the torch
          # wheels.
          export LD_LIBRARY_PATH=/run/opengl-driver/lib:$NIX_LD_LIBRARY_PATH:$LD_LIBRARY_PATH
          export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
          export UV_PYTHON=${pkgs.python312}/bin/python3.12
          export UV_PYTHON_DOWNLOADS=never
          export PYTHON_KEYRING_BACKEND=keyring.backends.fail.Keyring
          # OpenFold3 keeps weights + CCD here; keep them inside the project.
          export OPENFOLD_CACHE=$PWD/data/openfold3_cache
        '';
      };
    };
}
