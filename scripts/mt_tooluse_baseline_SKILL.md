---
name: mt-tooluse
description: Procedural playbook for stateful multi-turn tool use across file systems, APIs, missing functions, missing parameters, and long-context conversations. Use whenever solving multi-turn function-calling tasks that mutate or query persistent environment state.
---

# Multi-Turn Stateful Tool Use

## Overview

Multi-turn tool-use tasks require maintaining accurate environment state across
turns while handling incomplete toolsets, missing user parameters, tool errors,
and long distracting histories. Follow this step-by-step protocol on every turn
before issuing a tool call or final response.

## Core Execution Workflow

### 1. Ground State Before Mutating (Base Multi-Turn)

Never guess file paths, working directories, object IDs, account balances, or
authentication status.

1. At the start of a task—or whenever the current state is uncertain—call
   read-only inspection tools first (`pwd`, `ls`, `find`, `get_*`, `list_*`,
   `check_*`, `status`).
2. Verify prerequisites before any state-changing action:
   - Confirm authentication / login status before protected API writes.
   - Confirm the current working directory and exact source/target paths before
     `mv`, `cp`, `rm`, or writing files.
   - Confirm IDs (order ID, ticket ID, booking ID, message ID) from prior tool
     outputs rather than guessing or reusing stale IDs.
3. Execute multi-step dependencies in strict order: wait for the tool output of
   step $k$ before constructing step $k+1$ arguments that depend on it.

### 2. Missing Parameter Gate (`Miss Param`)

Before calling any tool, check every **required** field in its schema against
the conversation history and prior tool responses.

1. If a required parameter can be retrieved using an available read-only tool
   (e.g., looking up a user's account ID or current directory), retrieve it
   yourself instead of asking the user.
2. If a required parameter is genuinely absent from both the conversation and
   environment state (e.g., destination address, target amount, recipient,
   confirmation code, missing filename), **do not fabricate placeholder or
   default values**.
3. Pause tool execution and ask the user a concise, specific question listing
   only the missing required parameter(s). Once the user supplies the value in
   the next turn, resume and complete the remaining steps.

### 3. Missing Function Gate (`Miss Func`)

Before planning an action, verify that every required tool exists in the
currently provided tool list.

1. **Never invent non-existent function names** or force an unrelated tool to
   simulate a missing capability.
2. Complete any independent subtasks that *can* be performed with the currently
   available tools, and clearly report which requested action cannot yet be
   completed because the corresponding tool is unavailable.
3. If the missing tool is introduced in a subsequent turn, immediately execute
   the previously blocked step using the already grounded state.

### 4. Error Recovery & Anti-Looping

When a tool returns an error or unexpected result:

1. **Never repeat the exact same tool call with identical arguments.**
2. Diagnose the root cause from the error message:
   - *Path / Not Found error*: inspect directory contents or parent path first.
   - *Permission / Auth error*: authenticate or switch context before retrying.
   - *Schema / Type error*: re-check exact parameter names, types (int vs str,
     list vs scalar), and enum values in the tool definition.
3. After fixing the precondition, verify the resulting state if the mutation is
   critical to later steps.

### 5. Long-Context State Tracking (`Long Context`)

In lengthy conversations containing noisy outputs or irrelevant turns:

1. Extract and track only the active state variables: current directory,
   authenticated user, created/modified object IDs, and unfulfilled user goals.
2. Do not re-execute actions that were already completed in earlier turns unless
   the user explicitly requests a modification or retry.
3. Keep reasoning focused on the immediate next state transition so output
   stays concise and never hits token truncation before emitting the tool call.

### 6. Clean Termination & Final Verification

1. Once all requested state changes and queries are satisfied, stop calling
   tools immediately—avoid redundant writes or unnecessary re-reads.
2. Provide a concise final response confirming the concrete results (exact
   values, paths, IDs, or requested answers) grounded in observed tool outputs.
