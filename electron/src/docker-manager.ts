// docker-manager：检测 Docker、首次运行生成 docker/.env（随机数据库密码）、
// 启动 PostgreSQL 容器（compose up -d --wait）、产出数据库失败状态与"重试连接"。
//
// 进程创建与文件系统通过构造参数注入，便于测试与在非 Windows 环境复用。

import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { existsSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";

export interface DbFailure {
  ok: false;
  host: string;
  port: number;
  name: string;
  user: string;
  reason: string;
}

export interface DbOk {
  ok: true;
  host: string;
  port: number;
  name: string;
  user: string;
}

export type DbStatus = DbOk | DbFailure;

// 与 docker/docker-compose.yml 保持一致（宿主端口 54329，仅绑 127.0.0.1）。
const DB_HOST = "127.0.0.1";
const DB_PORT = 54329;
const DB_NAME = "idol0";
const DB_USER = "idol0";

export interface DockerManagerOptions {
  /** 仓库根目录（含 docker/ 子目录）。 */
  repoRoot: string;
  /** 注入的命令执行器（返回退出码）；缺省用 child_process.spawn。 */
  run?: (cmd: string, args: string[], cwd: string) => Promise<number>;
}

function defaultRun(cmd: string, args: string[], cwd: string): Promise<number> {
  return new Promise((resolve) => {
    const child = spawn(cmd, args, { cwd, stdio: "ignore", shell: false });
    child.on("error", () => resolve(-1));
    child.on("close", (code) => resolve(code ?? -1));
  });
}

export class DockerManager {
  private readonly repoRoot: string;
  private readonly run: (cmd: string, args: string[], cwd: string) => Promise<number>;

  constructor(opts: DockerManagerOptions) {
    this.repoRoot = opts.repoRoot;
    this.run = opts.run ?? defaultRun;
  }

  private get dockerDir(): string {
    return path.join(this.repoRoot, "docker");
  }

  private get envPath(): string {
    return path.join(this.dockerDir, ".env");
  }

  private get composePath(): string {
    return path.join(this.dockerDir, "docker-compose.yml");
  }

  /** 构造数据库连接串（供传给后端的 IDOL0_DB_DSN）。 */
  getDsn(): string {
    const password = this.readPassword();
    return `postgresql://${DB_USER}:${password}@${DB_HOST}:${DB_PORT}/${DB_NAME}`;
  }

  private readPassword(): string {
    if (!existsSync(this.envPath)) return "";
    const text = readFileSync(this.envPath, "utf-8");
    const m = text.match(/^POSTGRES_PASSWORD=(.*)$/m);
    return m ? m[1].trim() : "";
  }

  /** 首次运行时生成 docker/.env（随机密码）。已存在则不覆盖。 */
  ensureEnv(): void {
    if (existsSync(this.envPath)) return;
    const password = randomBytes(24).toString("base64url");
    writeFileSync(this.envPath, `POSTGRES_PASSWORD=${password}\n`, { encoding: "utf-8" });
  }

  /** Docker 是否可用（docker info 退出码 0）。 */
  async isDockerAvailable(): Promise<boolean> {
    return (await this.run("docker", ["info"], this.repoRoot)) === 0;
  }

  private failure(reason: string): DbFailure {
    return { ok: false, host: DB_HOST, port: DB_PORT, name: DB_NAME, user: DB_USER, reason };
  }

  /** 启动数据库容器并等待就绪。返回数据库状态（不含密码）。 */
  async start(): Promise<DbStatus> {
    if (!(await this.isDockerAvailable())) {
      return this.failure("Docker 不可用，请确认 Docker 已启动");
    }
    this.ensureEnv();
    const code = await this.run(
      "docker",
      ["compose", "-f", this.composePath, "up", "-d", "--wait"],
      this.repoRoot,
    );
    if (code !== 0) {
      return this.failure("数据库容器启动失败或未在超时内就绪");
    }
    return { ok: true, host: DB_HOST, port: DB_PORT, name: DB_NAME, user: DB_USER };
  }

  /** 退出时停止数据库容器（stopDbOnExit 为真时调用）。 */
  async stop(): Promise<void> {
    await this.run("docker", ["compose", "-f", this.composePath, "down"], this.repoRoot);
  }
}
