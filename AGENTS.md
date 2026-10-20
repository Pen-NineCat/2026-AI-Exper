## 1. 常用的工作区环境

如果需要访问外网，请检查代理是否就绪，否则请通知我。

npm 12.2.0 已经位于PATH路径。

python 3.14.7 已经位于PATH路径。

cargo 1.98.1 已经位于PATH路径。

C++ 工具链

先使用

```cmd
pushd "%VSINSTALLDIR%/VC/Auxiliary/Build"
vcvarsall.bat x64（或者x86）
popd
```

部署VC环境，再调用cmake，clang，clang-format，cl等工具，普通shell不一定包含这些工具，以及其路径不一定正确。

dotnet 11.0.100-rc.3.26522.148 已经位于PATH路径