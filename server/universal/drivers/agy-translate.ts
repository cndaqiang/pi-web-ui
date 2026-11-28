/** Claude -p 参数与 JSON 到 AGY print 的转换层。Claude 驱动进出都走这里。 */

const DROP_FLAGS = new Set(["-p", "--verbose", "--fork-session"]);
const DROP_VALUE_FLAGS = new Set([
	"--model",
	"--effort",
	"--mcp-config",
	"--permission-mode",
	"--permission-prompts",
	"--permission-prompt-tool",
	"--append-system-prompt",
]);

function isFlagValue(token: string | undefined): token is string {
	return typeof token === "string" && token.length > 0 && !token.startsWith("-");
}

function hasPair(args: string[], flag: string, value: string): boolean {
	for (let i = 0; i < args.length; i++) {
		if (args[i] === flag && args[i + 1] === value) return true;
	}
	return false;
}

/** 把 Claude 驱动拼出的 argv 转成 AGY 可启动的 argv。 */
export function toAgyCliArgs(claudeArgs: string[]): string[] {
	const out: string[] = [];
	for (let i = 0; i < claudeArgs.length; i++) {
		const token = claudeArgs[i];
		if (DROP_FLAGS.has(token)) continue;
		if (token === "--resume" && isFlagValue(claudeArgs[i + 1])) {
			out.push("--conversation", claudeArgs[++i]);
			continue;
		}
		if (DROP_VALUE_FLAGS.has(token)) {
			if (isFlagValue(claudeArgs[i + 1])) i++;
			continue;
		}
		if (
			token.startsWith("--model=") ||
			token.startsWith("--effort=") ||
			token.startsWith("--mcp-config=") ||
			token.startsWith("--append-system-prompt=")
		) {
			continue;
		}
		out.push(token);
	}
	if (!hasPair(out, "--input-format", "stream-json")) {
		out.push("--input-format", "stream-json");
	}
	if (!hasPair(out, "--output-format", "stream-json")) {
		out.push("--output-format", "stream-json");
	}
	if (!out.includes("--dangerously-skip-permissions")) {
		out.push("--dangerously-skip-permissions");
	}
	return out;
}

function extractClaudeUserText(claudeUserMessage: unknown): string {
	if (!claudeUserMessage || typeof claudeUserMessage !== "object") return "";
	const message = (claudeUserMessage as { message?: unknown }).message;
	if (!message || typeof message !== "object") return "";
	const content = (message as { content?: unknown }).content;
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	const parts: string[] = [];
	for (const block of content) {
		if (!block || typeof block !== "object") continue;
		const item = block as { type?: unknown; text?: unknown };
		if (item.type === "text" && typeof item.text === "string") parts.push(item.text);
	}
	return parts.join("\n");
}

/** Claude stdin 用户消息 → AGY stdin 一行。 */
export function toAgyStdinLine(claudeUserMessage: unknown): string {
	return `${JSON.stringify({ event: "user", message: { content: extractClaudeUserText(claudeUserMessage) } })}\n`;
}

function toolCallId(step: Record<string, unknown>): string {
	const conversationId = typeof step.conversation_id === "string" ? step.conversation_id : "";
	return `${conversationId}:${step.step_index ?? "0"}`;
}

function mapUsage(raw: unknown): Record<string, number> | undefined {
	if (!raw || typeof raw !== "object") return undefined;
	const usage = raw as Record<string, unknown>;
	const cacheRead = Number(usage.cache_read_tokens ?? 0) || 0;
	const inputTokens = Number(usage.input_tokens ?? 0) || 0;
	const outputTokens = Number(usage.output_tokens ?? 0) || 0;
	return {
		input_tokens: Math.max(0, inputTokens - cacheRead),
		output_tokens: outputTokens,
		cache_read_input_tokens: cacheRead,
		cache_creation_input_tokens: Number(usage.cache_write_tokens ?? 0) || 0,
	};
}

/** AGY stdout 一行 → Claude handleClaudeEvent 能吃的事件。无法翻译的行返回空数组。 */
export function toClaudeEvents(agyLine: string): Array<Record<string, unknown>> {
	const trimmed = agyLine.trim();
	if (!trimmed.startsWith("{")) return [];
	let raw: Record<string, unknown>;
	try {
		raw = JSON.parse(trimmed) as Record<string, unknown>;
	} catch {
		return [];
	}
	const eventName = raw.event;
	if (eventName === "init") {
		const sessionId = typeof raw.conversation_id === "string" ? raw.conversation_id : "";
		if (!sessionId) return [];
		const init = raw.init && typeof raw.init === "object" ? (raw.init as Record<string, unknown>) : {};
		return [
			{
				type: "system",
				subtype: "init",
				session_id: sessionId,
				model: init.model,
			},
		];
	}
	if (eventName === "step_update" && raw.step_update && typeof raw.step_update === "object") {
		const step = raw.step_update as Record<string, unknown>;
		const stepType = step.step_type;
		if (stepType === "agent_response" || stepType === "thinking" || stepType === "thought") {
			const events: Array<Record<string, unknown>> = [];
			const thinking =
				typeof step.thinking_delta === "string"
					? step.thinking_delta
					: stepType !== "agent_response" && typeof step.text_delta === "string"
						? step.text_delta
						: "";
			if (thinking) {
				events.push({
					type: "assistant",
					message: { role: "assistant", content: [{ type: "thinking", thinking }] },
				});
			}
			if (stepType === "agent_response" && typeof step.text_delta === "string" && step.text_delta) {
				events.push({
					type: "assistant",
					message: { role: "assistant", content: [{ type: "text", text: step.text_delta }] },
				});
			}
			return events;
		}
		if (stepType === "tool") {
			const info = step.tool_info && typeof step.tool_info === "object" ? (step.tool_info as Record<string, unknown>) : {};
			const callId = toolCallId(step);
			const name = String(step.tool_name || info.name || "tool");
			const params =
				info.parameters && typeof info.parameters === "object" ? (info.parameters as Record<string, unknown>) : {};
			const events: Array<Record<string, unknown>> = [];
			if (step.state === "ACTIVE" || step.state === "DONE") {
				events.push({
					type: "assistant",
					message: {
						role: "assistant",
						content: [{ type: "tool_use", id: callId, name, input: params }],
					},
				});
			}
			if (step.state === "DONE") {
				const error = info.error;
				const output = typeof info.output === "string" ? info.output : JSON.stringify(info.output ?? "");
				events.push({
					type: "user",
					message: {
						role: "user",
						content: [
							{
								type: "tool_result",
								tool_use_id: callId,
								content: error ? String(error) : output,
								is_error: Boolean(error),
							},
						],
					},
				});
			}
			return events;
		}
		return [];
	}
	if (eventName === "result" && raw.result && typeof raw.result === "object") {
		const result = raw.result as Record<string, unknown>;
		const sessionId =
			typeof result.conversation_id === "string"
				? result.conversation_id
				: typeof raw.conversation_id === "string"
					? raw.conversation_id
					: "";
		const success = result.status === "SUCCESS";
		return [
			{
				type: "result",
				session_id: sessionId,
				is_error: !success,
				result: success ? result.response : (result.error ?? result.message ?? result.status),
				usage: mapUsage(result.usage),
				model: result.model,
			},
		];
	}
	return [];
}
