# Host selection and coexistence

## Local lab

Alpha and Beta were checked by SSH under their existing aliases. Both reported the Core Ultra X7 358H in a NUC BOX-358H. The integrated device reported PCI ID 0xb08f. The Intel product specification identifies the integrated graphics as Arc B390. Alpha reported Ubuntu 26.04.1 LTS and Intel OpenCL 26.05.37020.3. Beta reported Windows 11 build 26300.10251 with driver 32.0.101.9033 and two 16 GiB sticks at 4800 MT/s. Compare each machine separately. This is not an isolated OS experiment.

Alpha had no active compute process or open GPU client at preflight. Beta reported no logged-in user, CPU samples of 6%, 0%, 1% and GPU samples of 0% before testing. Its initial Qwen3 30B worker registered 95% summed GPU engine utilization in a spot check. A spot check is not a sustained utilization measurement. Charlie had a Cascadia demo node and active OVMS processes, so no inference run was started there. No existing service was paused. Nova Lake was excluded by request. No historical Nova Lake materials are included.

The early GGUF staging and canceled compatibility test on Alpha preceded the choice of Cascadia/OpenVINO. No GGUF measurement entered this project. Test downloads were removed. Alpha and Beta use isolated working directories. The inference API binds to loopback. Cascadia also advertises its worker via its built-in LAN discovery and binds a latency probe port. No listener persists after worker shutdown.

## Intel cloud

All eight listed Lunar Lake systems had resident services. We excluded the systems with active compiles or interactive users and selected one unit whose GPU was idle and whose existing small model was explicitly assigned to the NPU. It had over 25 GiB free RAM, no logged-in user, no established connections on either inference listener, and unchanged OVMS byte counters between manual observations. The prior service and fleet client stay running.

The guard in `scripts/idle.py` runs locally on that unit. It requires the pre-inspected NPU server and checks for 60 idle seconds before a download or inference job. It checks service identity and byte counts, non-listening OVMS connections, user logins, new Python or other compute jobs, service CPU use, and free RAM while the benchmark runs. A change or monitoring error stops the benchmark process and its own children only. The controller stops the remaining queue on nonzero exit. There is no automatic restart. It is a sampled guard, not an exclusive scheduler reservation.
