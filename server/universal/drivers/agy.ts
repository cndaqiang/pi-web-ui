import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { createInterface } from "node:readline";
import type { Writable } from "node:stream";
import { homedir } from "node:os";
import { join } from "node:path";
import { probeEngineCliVersion, resolveEngineCliLaunch } from "../../engine-cli.js";
import { spawnChildPiped, type SpawnedChild } from "../../spawn-child.js";
import { BaseAgentDriver, type AgentCapabilities, type AgentEventSink, type AgentTurnMeta } from "../driver-base.js";
import type { PromptAttachment } from "../../protocol.js";
import { describeCliAttachment } from "../universal-attachments.js";
import { toAgyCliArgs, toAgyStdinLine, toClaudeEvents } from "./agy-translate.js";

export interface AgyDriverOptions {
	executablePath?: string;
	extraArgs?: string[];
	defaultModel?: string;
	agentDir?: string;
	dataDir?: string;
}

/** 探测本机 Antigravity (`agy`) CLI 是否可用及版本号。 */
export async function probeAgy(
	executablePath?: string,
	refresh = false,
): Promise<{ available: boolean; version?: string; error?: string }> {
	const result = await probeEngineCliVersion("agy", executablePath, refresh);
	return result.available && result.version
		? { ...result, version: result.version.replace(/^(?:agy|antigravity)\s+/i, "") }
		: result;
}

function toolResultText(content: unknown): string {
	if (typeof content === "string") return content;
	if (Array.isArray(content)) {
		return content
			.map((block) => {
				if (block && typeof block === "object") {
					const b = block as Record<string, unknown>;
					if (b.type === "text" && typeof b.text === "string") return b.text;
					if (b.type === "image") return "[image]";
				}
				return JSON.stringify(block);
			})
			.join("\n");
	}
	return JSON.stringify(content ?? "");
}

/**
 * AGY print 驱动：argv/stdin/stdout 先按 Claude -p 拼好，再经转换层交给 agy。
 * handleClaudeEvent 保持 Claude 形状。
 */
export class AgyDriver extends BaseAgentDriver {
	readonly id = "agy";
	readonly name = "Antigravity";
	readonly capabilities: AgentCapabilities = {
		supportsTreeFork: false,
		supportsHistoryEdit: false,
		supportsToolPromptOverride: false,
		supportsModelSwitch: true,
		supportsThinkingLevels: false,
		supportsAskUser: false,
		supportsSubagents: true,
		mcpTransport: "none",
		systemPromptChannel: "turn-prefix",
	};

	private readonly executablePath: string | undefined;
	private readonly staticExtraArgs: string[];
	private readonly agentDir: string;
	private currentModel = "default";
	private activeSessionId: string | null = null;
	private activeProcess: ChildProcessWithoutNullStreams | null = null;
	private activeStop: SpawnedChild["stop"] | null = null;
	private aborted = false;
	private turnSeq = 0;
	private lastErrorHint = "";
	private turnHadText = false;
	private turnCompleteEmitted = false;
	private resultFailed = false;
	private currentThinkingLevel = "medium";
	private readonly seenToolStarts = new Set<string>();
	private readonly seenToolEnds = new Set<string>();
	private activeStdin: Writable | null = null;
	private systemPromptAppendix = "";
	private initModel: string | undefined;

	constructor(cwd: string, opts?: AgyDriverOptions) {
		super(cwd);
		this.executablePath = opts?.executablePath;
		this.staticExtraArgs = opts?.extraArgs ?? [];
		this.currentModel = opts?.defaultModel?.replace(/^agy\//, "") || "default";
		this.agentDir = opts?.agentDir || process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
	}

	async createSession(): Promise<string> {
		this.activeSessionId = null;
		return "";
	}

	async resumeSession(sessionId: string): Promise<void> {
		this.activeSessionId = sessionId || null;
	}

	getActiveSessionId(): string {
		return this.activeSessionId ?? "";
	}

	async setModel(modelId: string): Promise<void> {
		this.currentModel = modelId.replace(/^agy\//, "");
	}

	override setSystemPromptAppendix(appendix: string): void {
		this.systemPromptAppendix = appendix.trim();
	}

	override setThinkingLevel(level: string): void {
		this.currentThinkingLevel = level;
	}

	override getSupportedThinkingLevels(): string[] {
		return ["off", "low", "medium", "high", "xhigh", "max"];
	}

	async listModels(): Promise<Array<{ id: string; name: string }>> {
		return [{ id: "default", name: "Antigravity config default" }];
	}

	/** 与 ClaudeCodeDriver.buildUserMessage 相同的用户消息形状，图片块不传给 AGY。 */
	buildUserMessage(prompt: string, attachments: PromptAttachment[] | undefined): Record<string, unknown> {
		const notes: string[] = [];
		for (const att of attachments ?? []) {
			const note = describeCliAttachment(att);
			if (note) notes.push(note);
		}
		const text = notes.length ? `${notes.join("\n")}\n\n${prompt}` : prompt;
		return { type: "user", message: { role: "user", content: [{ type: "text", text }] } };
	}

	async sendPrompt(prompt: string, attachments: PromptAttachment[] | undefined, sink: AgentEventSink): Promise<void> {
		const mySeq = ++this.turnSeq;
		this.aborted = false;
		this.lastErrorHint = "";
		this.turnHadText = false;
		this.turnCompleteEmitted = false;
		this.resultFailed = false;
		this.seenToolStarts.clear();
		this.seenToolEnds.clear();
		this.initModel = undefined;

		// 从 ClaudeCodeDriver.sendPrompt 复制的 argv，随后交给转换层。
		const claudeArgs = [
			"-p",
			"--input-format",
			"stream-json",
			"--output-format",
			"stream-json",
			"--verbose",
			...this.staticExtraArgs,
			"--permission-mode",
			"bypassPermissions",
			"--permission-prompt-tool",
			"stdio",
		];
		const targetModel = this.currentModel.includes("/")
			? this.currentModel.slice(this.currentModel.indexOf("/") + 1)
			: this.currentModel;
		if (targetModel && targetModel !== "default") {
			claudeArgs.push("--model", targetModel);
		}
		if (this.currentThinkingLevel && this.currentThinkingLevel !== "off") {
			claudeArgs.push("--effort", this.currentThinkingLevel);
		}
		if (this.activeSessionId) {
			claudeArgs.push("--resume", this.activeSessionId);
		}
		if (this.systemPromptAppendix) {
			claudeArgs.push("--append-system-prompt", this.systemPromptAppendix);
		}

		const agyArgs = toAgyCliArgs(claudeArgs);
		const userMessage = this.buildUserMessage(prompt, attachments);
		const launch = resolveEngineCliLaunch("agy", { executablePath: this.executablePath, cwd: this.cwd });

		let proc: ChildProcessWithoutNullStreams;
		try {
			const spawned = spawnChildPiped({
				cmd: launch.file,
				args: [...launch.args, ...agyArgs],
				cwd: this.cwd,
				env: { ...process.env, NO_COLOR: "1" },
			});
			proc = spawned.child;
			this.activeStop = spawned.stop;
			this.activeStdin = proc.stdin;
			proc.stdin.on("error", () => {});
			proc.stdin.write(toAgyStdinLine(userMessage));
		} catch (err: unknown) {
			const msg = err instanceof Error ? err.message : String(err);
			sink.onError(`无法启动 Antigravity CLI: ${msg}。请确认 PATH 中有 agy 且已登录。`);
			return;
		}

		this.activeProcess = proc;

		if (proc.stdout) {
			const rl = createInterface({ input: proc.stdout, terminal: false });
			rl.on("line", (line: string) => {
				if (mySeq !== this.turnSeq) return;
				for (const event of toClaudeEvents(line)) {
					if (event.type === "system" && typeof event.model === "string" && event.model) {
						this.initModel = event.model;
					}
					if (event.type === "result" && !event.model && this.initModel) {
						event.model = this.initModel;
					}
					this.handleClaudeEvent(event, sink);
				}
			});
		}

		let stderrOutput = "";
		if (proc.stderr) {
			proc.stderr.on("data", (chunk: Buffer) => {
				stderrOutput = (stderrOutput + chunk.toString("utf-8")).slice(-8000);
			});
		}

		return new Promise<void>((resolve) => {
			proc.on("error", (err: Error) => {
				if (mySeq !== this.turnSeq) {
					resolve();
					return;
				}
				if (this.activeProcess === proc) {
					this.activeProcess = null;
					this.activeStop = null;
				}
				if (!this.aborted) {
					sink.onError(`Antigravity 进程启动失败: ${err.message}`);
				}
				resolve();
			});

			proc.on("close", (code: number | null) => {
				this.activeStdin = null;
				if (mySeq !== this.turnSeq) {
					resolve();
					return;
				}
				if (this.activeProcess === proc) {
					this.activeProcess = null;
					this.activeStop = null;
				}
				if (this.aborted) {
					resolve();
					return;
				}
				if ((code !== 0 && code !== null) || this.resultFailed) {
					const errHint = this.lastErrorHint || stderrOutput.trim() || `Exit code ${code}`;
					sink.onError(`Antigravity 执行退出 (code ${code}): ${errHint}`);
				} else if (!this.turnCompleteEmitted) {
					const meta: AgentTurnMeta = { model: this.initModel ?? this.currentModel };
					sink.onTurnComplete(meta);
				}
				resolve();
			});
		});
	}

	private noteSessionId(sessionId: unknown, sink: AgentEventSink): void {
		if (typeof sessionId !== "string" || !sessionId || sessionId === this.activeSessionId) return;
		this.activeSessionId = sessionId;
		sink.onSessionStarted?.(sessionId);
	}

	private handleClaudeEvent(event: Record<string, unknown>, sink: AgentEventSink): void {
		if (event.type === "stream_event" && event.event && typeof event.event === "object") {
			this.handleClaudeEvent(event.event as Record<string, unknown>, sink);
			return;
		}

		const type = String(event.type ?? "");

		if (type === "system") {
			this.noteSessionId(event.session_id, sink);
		}

		if (type === "assistant") {
			const msg = event.message as Record<string, unknown> | undefined;
			if (msg && Array.isArray(msg.content)) {
				for (const item of msg.content) {
					if (item && typeof item === "object") {
						const block = item as Record<string, unknown>;
						if (block.type === "thinking" && typeof block.thinking === "string" && block.thinking.trim()) {
							sink.onThinkingDelta(block.thinking);
						} else if (block.type === "text" && typeof block.text === "string" && block.text.trim()) {
							sink.onTextDelta(block.text);
							this.turnHadText = true;
						} else if (block.type === "tool_use") {
							this.startTool(block, sink);
						}
					}
				}
			}
			if (event.error) {
				this.lastErrorHint = typeof event.error === "string" ? event.error : JSON.stringify(event.error);
			}
		}

		if (type === "user") {
			const msg = event.message as Record<string, unknown> | undefined;
			if (msg && Array.isArray(msg.content)) {
				for (const item of msg.content) {
					if (item && typeof item === "object" && (item as Record<string, unknown>).type === "tool_result") {
						this.endTool(item as Record<string, unknown>, sink);
					}
				}
			}
		}

		if (type === "result") {
			this.noteSessionId(event.session_id, sink);
			if (event.is_error) {
				const detail = event.result ?? (Array.isArray(event.errors) ? event.errors.join("; ") : event.subtype);
				if (detail) this.lastErrorHint = typeof detail === "string" ? detail : JSON.stringify(detail);
			} else if (!this.turnHadText && typeof event.result === "string" && event.result.trim()) {
				sink.onTextDelta(event.result.trim());
				this.turnHadText = true;
			}
			const usage = event.usage as Record<string, number> | undefined;
			const costUSD = typeof event.total_cost_usd === "number" ? event.total_cost_usd : undefined;
			const inputTokens = usage?.input_tokens ?? 0;
			const outputTokens = usage?.output_tokens ?? 0;
			const cacheReadTokens = usage?.cache_read_input_tokens ?? 0;
			const cacheWriteTokens = usage?.cache_creation_input_tokens ?? 0;
			try {
				this.activeStdin?.end();
			} catch {}
			this.activeStdin = null;
			if (event.is_error) {
				this.resultFailed = true;
				return;
			}
			this.turnCompleteEmitted = true;
			sink.onTurnComplete({
				usage: usage ? { inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, costUSD } : undefined,
				costUSD,
				contextTokens: inputTokens > 0 ? inputTokens + outputTokens : undefined,
				model: typeof event.model === "string" ? event.model : (this.initModel ?? this.currentModel),
			});
		}
	}

	private startTool(block: Record<string, unknown>, sink: AgentEventSink): void {
		const callId = String(block.id ?? `tool_${Date.now()}`);
		if (this.seenToolStarts.has(callId)) return;
		this.seenToolStarts.add(callId);
		sink.onToolStart(callId, String(block.name ?? "tool"), (block.input as Record<string, unknown>) ?? {});
	}

	private endTool(block: Record<string, unknown>, sink: AgentEventSink): void {
		const toolId = String(block.tool_use_id ?? block.id ?? "");
		if (!toolId || this.seenToolEnds.has(toolId)) return;
		this.seenToolEnds.add(toolId);
		const content = toolResultText(block.content);
		sink.onToolEnd(toolId, block.is_error ? { error: content } : { output: content });
	}

	async abort(): Promise<void> {
		this.turnSeq++;
		this.aborted = true;
		const proc = this.activeProcess;
		if (proc) {
			const stop = this.activeStop;
			this.activeProcess = null;
			this.activeStop = null;
			if (stop) void stop().catch(() => {});
		}
	}

	async dispose(): Promise<void> {
		await this.abort();
	}
}
