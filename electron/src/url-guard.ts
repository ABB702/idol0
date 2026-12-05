// 外链协议白名单（需求 11.3、11.6）。
// 只有可解析为 URL、协议为 http: / https:、长度不超过 2048 的链接才允许在系统浏览器中打开；
// 其余一律拒绝（不受支持的协议）。

const MAX_URL_LENGTH = 2048;

export interface OpenExternalDecision {
  opened: boolean;
  reason?: "unsupported_protocol" | "too_long" | "invalid_url";
}

/** 判断一个链接是否允许在外部浏览器打开。纯函数，便于属性测试。 */
export function shouldOpenExternal(input: unknown): boolean {
  if (typeof input !== "string") return false;
  if (input.length === 0 || input.length > MAX_URL_LENGTH) return false;
  let url: URL;
  try {
    url = new URL(input);
  } catch {
    return false;
  }
  return url.protocol === "http:" || url.protocol === "https:";
}

/**
 * 实际打开外链（注入 opener 以便测试）。返回打开结果；被拒绝时带原因。
 * opener 通常为 Electron 的 shell.openExternal。
 */
export async function openExternalGuarded(
  input: unknown,
  opener: (url: string) => Promise<void>,
): Promise<OpenExternalDecision> {
  if (typeof input !== "string" || input.length === 0) {
    return { opened: false, reason: "invalid_url" };
  }
  if (input.length > MAX_URL_LENGTH) {
    return { opened: false, reason: "too_long" };
  }
  if (!shouldOpenExternal(input)) {
    return { opened: false, reason: "unsupported_protocol" };
  }
  await opener(input);
  return { opened: true };
}
