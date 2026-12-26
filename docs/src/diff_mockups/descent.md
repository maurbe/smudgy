# Fit a map

With gradients, `smudgy` can run backwards: given a map, find particles that produce it. Each step deposits the particles, compares the result with the target and moves every particle a little in the direction that lowers the difference.

```{raw} html
<div class="smudgy-diff-descent"></div>
<noscript><p>The live demo needs JavaScript.</p></noscript>
```

## What to look for

+ **Drag a particle away** while the fit runs. Its gradient brings it back, as long as its kernel still overlaps the structure.
+ **Weights only.** The particles stay where they are, so the fit can only make them lighter or heavier, and stops at a higher loss.
