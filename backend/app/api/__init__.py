"""HTTP 路由包。

约定：本包下每个公开模块（文件名不以 ``_`` 开头）导出名为 ``router`` 的
``fastapi.APIRouter``，``app.main.create_app`` 会通过 ``pkgutil`` 自动发现并以 ``/api`` 前缀挂载。
新增路由只需新增模块，无需修改 ``main.py``。路由内不要自带 ``/api`` 前缀。
"""
