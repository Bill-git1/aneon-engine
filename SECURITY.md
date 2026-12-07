# Security policy

ANEon Engine v0.1.0 is a local experimental inference service using private Apple Neural Engine APIs. The HTTP server binds to 127.0.0.1 and has no authentication. Do not expose its port to an untrusted network or place it behind a public proxy without an independent authentication and isolation layer.

The service accepts model prompts and tool definitions, but tool execution belongs to the client. OpenClaw's tool permissions and compaction safeguards remain important. Use a narrow per-agent tool profile and keep secrets out of prompts and logs.

Report security issues privately through this repository's GitHub security advisory feature when available. Do not place credentials, private OpenClaw configuration, session data or model-access tokens in public issues. Include a minimal reproduction and affected version. The project does not distribute model weights.
