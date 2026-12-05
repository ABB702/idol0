// preload：通过 contextBridge 只暴露白名单通道给渲染进程，映射为 window.idol0。

import { contextBridge, ipcRenderer } from "electron";

// 沙箱（sandbox: true）下的 preload 只能 require electron 等少数内置模块，
// 不能引用本地文件（ipc.ts 还会引入仅主进程可用的 ipcMain），因此通道名在此内联。
// 必须与 ipc.ts 中的 CHANNELS 保持一致。
const CHANNELS = {
  getConfig: "backend:getConfig",
  status: "backend:status",
  retryBackend: "backend:retry",
  getLogs: "backend:getLogs",
  retryDb: "db:retry",
  openExternal: "shell:openExternal",
  openLogDir: "shell:openLogDir",
  saveFile: "dialog:saveFile",
} as const;

const bridge = {
  getConfig: () => ipcRenderer.invoke(CHANNELS.getConfig),

  onBackendStatus: (cb: (status: unknown) => void) => {
    const listener = (_evt: unknown, status: unknown) => cb(status);
    ipcRenderer.on(CHANNELS.status, listener);
    return () => ipcRenderer.removeListener(CHANNELS.status, listener);
  },

  retryBackend: () => ipcRenderer.invoke(CHANNELS.retryBackend),
  getBackendLogs: () => ipcRenderer.invoke(CHANNELS.getLogs),
  retryDb: () => ipcRenderer.invoke(CHANNELS.retryDb),
  openExternal: (url: string) => ipcRenderer.invoke(CHANNELS.openExternal, url),
  openLogDir: (path: string) => ipcRenderer.invoke(CHANNELS.openLogDir, path),
  saveFile: (options: { defaultPath?: string; content: string }) =>
    ipcRenderer.invoke(CHANNELS.saveFile, options),
};

contextBridge.exposeInMainWorld("idol0", bridge);
