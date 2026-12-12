# Genesis browser-hosting gate (experimental; not deployed)

Goal: use the existing owner sign-in and run our own checkpoint locally in a browser without a paid inference server. The browser model is a downloadable copy; a recipient who has downloaded weights can retain them. Do not treat client-side execution as protection of a secret model or as revocable offline execution.

## Staged acceptance gates
1. Export the frozen checkpoint to ONNX and establish numeric and greedy token parity against PyTorch, including padding and duplicate copy indices. Run actual single-threaded Chromium WASM inference with all requests confined to the loopback static server. Measure model bytes and latency. Do not expose artifacts via Pages.
2. Match the browser tokenizer against Python tokenizer.json for plain text, punctuation, non-ASCII, dialogue markers and decoding/stopping. Test full arbitrary-text generation in a Web Worker, bounded input and output, cancellation and error recovery. Verify on a real low-end Android device before claiming mobile performance.
3. Only after portability passes: create a separate **private** Storage bucket for versioned model assets. Use a server-controlled SELECT policy restricted to the immutable verified owner user ID (auth.uid()), with an exact bucket scope; no INSERT/UPDATE/DELETE grants to browser users. Inspect existing policies for permissive overlapping access. No service-role credentials in browser, repository or output. Use authenticated download rather than public URLs; do not put model files into the public site build. Validate storage quota, maximum individual object size, and egress before proceeding. Do not create a policy containing an invented owner ID.
4. Test authorized download, unauthenticated rejection and a different authenticated user's rejection using test-only objects/accounts before transferring model weights. Confirm sign-out removes the in-memory session and clears chat, terminates the worker, and suppresses outstanding responses. Do not store model blobs or private conversations in persistent browser storage by default. Client-side sign-out cannot recall already delivered bytes.
5. Prepare a separate opt-in owner-only experimental UI, preserving existing Observatory memory chat, evidence reasoning, worker, questionnaires and submission tables. No release until security tests and explicit review. Model and runtime assets pinned by version and integrity; no third-party script from unpinned CDN. No use of model confidence as factual verification.

Existing Observatory uses a Supabase PKCE sign-in, auth.getUser() and confirmed owner email for UI gating, with owner-only server functions. Reuse its login session, but do not rely on UI email comparison as storage authorization. Owner UUID must be verified from actual auth records before provisioning. Browser inference does not run when the page is closed: existing research worker remains independent, and persistent reasoning integration is separate.

References:
- https://onnxruntime.ai/docs/tutorials/web/
- https://onnxruntime.ai/docs/tutorials/web/deploy.html
- https://huggingface.co/docs/tokenizers/main/getting-started/javascript
- https://supabase.com/docs/guides/storage/security/access-control
- https://supabase.com/docs/guides/storage/serving/downloads

No production changes, paid services or storage provisioning are authorized by this document.
