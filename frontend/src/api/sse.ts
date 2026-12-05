// SSE（Server-Sent Events）解析器：基于 ReadableStream，不使用浏览器 EventSource
// （EventSource 不支持自定义 Authorization 头）。
//
// 解析规则（W3C SSE 的子集，匹配后端 events.py / chat.py 的帧格式）：
// - 事件之间以空行分隔（\n\n 或 \r\n\r\n）。
// - 每帧由若干行组成；以 ": " 开头的行是注释（如 ": ping"、": connected"），整帧忽略。
// - "event:" 行给出事件类型，缺省为 "message"。
// - "data:" 行给出数据；多行 data 以 \n 拼接。
// - 后端 data 均为单行 JSON。
//
// 分帧在字节 / 字符流层面进行，能正确处理一个 chunk 跨越多帧、一帧跨越多个 chunk 的情况。

export interface SseEvent {
  event: string;
  data: string;
}

/** 增量帧解析器：喂入文本片段，产出完整事件。 */
export class SseFrameParser {
  private buffer = "";

  /** 喂入一段文本，返回本次能解析出的完整事件（可能为空）。 */
  push(chunk: string): SseEvent[] {
    this.buffer += chunk;
    const events: SseEvent[] = [];
    // 以空行切分完整帧；统一换行后按 \n\n 分割。
    const normalized = this.buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    const parts = normalized.split("\n\n");
    // 最后一段可能是不完整的帧，留在 buffer 里。
    this.buffer = parts.pop() ?? "";
    for (const raw of parts) {
      const evt = parseFrame(raw);
      if (evt) events.push(evt);
    }
    return events;
  }

  /** 流结束时调用：若缓冲里还有一个完整（但没有尾随空行）的帧，解析它。 */
  flush(): SseEvent[] {
    const rest = this.buffer.trim();
    this.buffer = "";
    if (!rest) return [];
    const evt = parseFrame(rest);
    return evt ? [evt] : [];
  }
}

/** 解析单个帧文本。纯注释帧（只有 ": ..." 行、无 data）返回 null。 */
function parseFrame(raw: string): SseEvent | null {
  let event = "message";
  const dataLines: string[] = [];
  let hasData = false;
  for (const line of raw.split("\n")) {
    if (line === "" || line.startsWith(":")) {
      continue; // 注释行 / 空行
    }
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") {
      event = value;
    } else if (field === "data") {
      dataLines.push(value);
      hasData = true;
    }
    // 其他字段（id、retry）后端不使用，忽略。
  }
  if (!hasData) return null;
  return { event, data: dataLines.join("\n") };
}

/**
 * 从一个 fetch Response 的 body 读取并逐个产出 SSE 事件。
 * 调用方可通过传入的 AbortSignal 中断（fetch 层面）。
 */
export async function* readSseStream(
  body: ReadableStream<Uint8Array>,
  signal?: AbortSignal,
): AsyncGenerator<SseEvent> {
  const reader = body.getReader();
  const decoder = new TextDecoder("utf-8");
  const parser = new SseFrameParser();
  try {
    while (true) {
      if (signal?.aborted) return;
      const { done, value } = await reader.read();
      if (done) break;
      const text = decoder.decode(value, { stream: true });
      for (const evt of parser.push(text)) {
        yield evt;
      }
    }
    for (const evt of parser.flush()) {
      yield evt;
    }
  } finally {
    reader.releaseLock();
  }
}
