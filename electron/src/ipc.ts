// IPC 通道定义与主进程处理器装配。仅暴露白名单通道，主进程对参数做二次校验。

import { ipcMain, shell, dialog, type BrowserWindow } from "electron";
import { writeFile } from "node:fs/promises";
import { openExternalGuarded } from "./url-guard";
import type { BackendManager } from "./backend-manager";
import type { DockerManager, DbStatus } from "./docker-manager";

export const CHANNELS = {
  getConfig: "backend:getConfig",
  status: "backend:status",
  retryBackend: "backend:retry",
  getLogs: "backend:getLogs",
  retryDb: "db:retry",
  openExternal: "shell:openExternal",
  openLogDir: "shell:openLogDir",
  saveFile: "dialog:saveFile",
} as const;

export interface IpcContext {
  window: BrowserWindow;
  backend: BackendManager;
  docker: DockerManager;
  /** 重新连接数据库（返回最新状态）。 */
  retryDb: () => Promise<DbStatus>;
  /** 日志目录绝对路径提供者（从后端 /logs/dir 或默认推导）。 */
  getLogDir: () => Promise<string>;
}

/** 注册全部 IPC 处理器。handle 形式的通道返回 Promise 结果。 */
export function registerIpc(ctx: IpcContext): void {
  ipcMain.handle(CHANNELS.getConfig, () => ctx.backend.getConfig());

  ipcMain.handle(CHANNELS.retryBackend, async () => {
    await ctx.backend.retry();
  });

  ipcMain.handle(CHANNELS.getLogs, () => ctx.backend.getLogs());

  ipcMain.handle(CHANNELS.retryDb, async () => {
    return ctx.retryDb();
  });

  ipcMain.handle(CHANNELS.openExternal, async (_evt, url: unknown) => {
    // 主进程二次校验：只允许 http/https，长度限制由 url-guard 执行。
    return openExternalGuarded(url, (u) => shell.openExternal(u));
  });

  ipcMain.handle(CHANNELS.openLogDir, async (_evt, dirPath: unknown) => {
    const resolved = typeof dirPath === "string" && dirPath ? dirPath : await ctx.getLogDir();
    await shell.openPath(resolved);
  });

  ipcMain.handle(CHANNELS.saveFile, async (_evt, options: unknown) => {
    const opts = (options ?? {}) as { defaultPath?: string; content?: string };
    const content = typeof opts.content === "string" ? opts.content : "";
    const result = await dialog.showSaveDialog(ctx.window, {
      defaultPath: typeof opts.defaultPath === "string" ? opts.defaultPath : undefined,
      filters: [{ name: "Markdown", extensions: ["md"] }],
    });
    if (result.canceled || !result.filePath) {
      return { ok: false, canceled: true };
    }
    try {
      // content 为空时表示由后端写文件（导出 API）；这里只返回选中的路径。
      if (content) await writeFile(result.filePath, content, { encoding: "utf-8" });
      return { ok: true, path: result.filePath };
    } catch (err) {
      return { ok: false, reason: (err as Error).message };
    }
  });
}

/** 向渲染进程推送后端状态。 */
export function sendBackendStatus(window: BrowserWindow, status: unknown): void {
  if (!window.isDestroyed()) {
    window.webContents.send(CHANNELS.status, status);
  }
}
