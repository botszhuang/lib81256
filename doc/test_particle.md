---
title: "Test Particle"
author: "botszhuang"
date: 2026-10-26
---
[← Back to README](../readme.md)

# Test Particle
- [Leapfrog Integration](#leapfrog-integration)
- [Asynchronous Execution Pipeline](#asynchronous-execution-pipeline)

## Leapfrog Integration

In Leapfrog scheme, the velocity is evaluated at half-integer time steps to maintain time-reversibility and energy conservation.

### Step 0: Initialization

Before the main loop begins, establish the initial half-step velocity:
$$x = x_0$$
$$a = A(x) \quad \text{(Compute initial acceleration)}$$
$$v_{1/2} = v_0 + \left(\frac {a \cdot \Delta t}{2} \right)$$

### Main Loop
Execute the following steps sequentially for each time step:
#### 1. Drift: $$x_{new} = x_{old} + ( v_{1/2} \cdot \Delta t)$$
#### 2. Compute the acceleration: $$a_{new} = A(x_{new})$$
#### 3. Update the velocity: $$v_{1/2, new} = v_{1/2, old} + (a_{new} \cdot \Delta t)$$

## Asynchronous Execution Pipeline

The engine overlaps computation, memory transfers, and I/O using parallel streams to maximize hardware utilization.

```text
Time --------------------------------------------------------------------------------------------->

Compute Engine :  [ Compute X ] [ Compute A ] [ Compute V ]
(stream_calc)

Copy Engine    :                [ Copy X ]    [ Copy A ]   [ Copy V ]
(stream_copy)

Output Engine  :                                           [ Output X ] [ Output A ] [ Output V ]
(stream_print)
```


[← Back to README](../readme.md)
