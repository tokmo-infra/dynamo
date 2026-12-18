<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# B300 Flash 1214 KV router

Use the argument vector and environment in [router.json](router.json) on the
existing KV frontend. Keep discovery, bind addresses and model routing in the
host deployment. The hash identifies the tested frontend wheel.

The decode active request weight is 1024. It changes how the KV router scores
busy decode ranks. No new load balancer is required. Keep session affinity at
14400 seconds and verify one DP8 decoder and four DP2 prefill workers before
admission. Check the effective command line, KV event source mismatch gauge,
queue depth and per-rank request deltas during rollout.

To roll back, restore the preceding frontend without the explicit decode
weight after draining the updated frontend.
