// Electron 主进程入口。
//
// 要点（需求 1.1、1.2、1.5、1.8、1.10、11.3、11.6、16.8、20.7）：
// - requestSingleInstanceLock：第二个实例恢复并聚焦已有窗口，不启动新后端；
// - 窗口 contextIsolation / sandbox 开启，nodeIntegration 关闭；
// - setWindowOpenHandler 返回 deny，will-navigate 拦截外部导航；
// - 启动序列：docker-manager → backend-manager → 显示主界面。

import { app, BrowserWindow } from "electron";
import path from "node:path";
import { DockerManager, type DbStatus } from "./docker-manager";
import { BackendManager } from "./backend-manager";
import { registerIpc, sendBackendStatus } from "./ipc";

// electron/dist/main.js -> electron/ -> 仓库根目录
const REPO_ROOT = path.resolve(__dirname, "..", "..");
const isDev = !app.isPackaged;
const DEV_URL = "http://127.0.0.1:5173";

let mainWindow: BrowserWindow | null = null;
let dbStatus: DbStatus | null = null;

const docker = new DockerManager({ repoRoot: REPO_ROOT });
const backend = new BackendManager({ repoRoot: REPO_ROOT }, () => docker.getDsn());

function createWindow(): BrowserWindow {
  const win = new BrowserWindow({
    width: 1280,
    height: 860,
    show: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });

  // 禁止弹出新窗口与跨域导航。
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (event, url) => {
    const current = isDev ? DEV_URL : "file://";
    if (!url.startsWith(current)) event.preventDefault();
  });

  if (isDev) {
    void win.loadURL(DEV_URL);
  } else {
    void win.loadFile(path.join(REPO_ROOT, "frontend", "dist", "index.html"));
  }
  return win;
}

async function startSequence(): Promise<void> {
  // 1. 数据库
  dbStatus = await docker.start();
  // 2. 后端（即便数据库失败也启动后端，让 /health 报告数据库状态）
  await backend.start();
}

function wireStatus(win: BrowserWindow): void {
  backend.onStatus((status) => {
    sendBackendStatus(win, { ...status, db: dbStatus });
  });
}

function registerHandlers(win: BrowserWindow): void {
  registerIpc({
    window: win,
    backend,
    docker,
    retryDb: async () => {
      dbStatus = await docker.start();
      return dbStatus;
    },
    getLogDir: async () => path.join(app.getPath("userData"), "logs"),
  });
}

// 单实例锁
const gotLock = app.requestSingleInstanceLock();
if (!gotLock) {
  app.quit();
} else {
  app.on("second-instance", () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(() => {
    mainWindow = createWindow();
    registerHandlers(mainWindow);
    wireStatus(mainWindow);
    void startSequence();

    app.on("activate", () => {
      if (BrowserWindow.getAllWindows().length === 0) {
        mainWindow = createWindow();
        registerHandlers(mainWindow);
        wireStatus(mainWindow);
      }
    });
  });

  app.on("window-all-closed", () => {
    if (process.platform !== "darwin") app.quit();
  });

  app.on("before-quit", async (event) => {
    // 先优雅关闭后端；若配置了 stopDbOnExit 再停库。
    event.preventDefault();
    await backend.stop();
    app.exit(0);
  });
}
