"""服务装配包。

本包下每个公开模块（不以下划线开头）导出 ``register(container)``，由
:func:`app.services.service_lifespan` 在数据库就绪后按模块名顺序调用。
``register`` 可以是同步或异步函数；返回可调用对象时将其登记为关闭回调。
"""
