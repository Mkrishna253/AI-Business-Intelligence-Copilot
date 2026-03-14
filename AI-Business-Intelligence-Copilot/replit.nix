{ pkgs }:
{
  deps = [
    pkgs.python311Full
    pkgs.python311Packages.pandas
    pkgs.python311Packages.numpy
    pkgs.python311Packages.scikit-learn
    pkgs.python311Packages.matplotlib
    pkgs.python311Packages.joblib
    pkgs.python311Packages.fastapi
    pkgs.python311Packages.uvicorn
  ];
}