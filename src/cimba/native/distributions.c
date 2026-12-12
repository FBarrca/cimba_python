/* Per-input RNGs and native samplers. The simulation and replay paths both
 * call these routines, isolated from the engine's model-internal stream. */
#include <math.h>
#include <stdlib.h>

#include "inputs.h"

static uint64_t splitmix64(uint64_t *state)
{
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static uint64_t next64(cpy_input_slot *slot)
{
    uint64_t *s = slot->stream_state;
    const uint64_t value = s[0] + s[1] + s[3]++;
    s[0] = s[1] ^ (s[1] >> 11);
    s[1] = s[2] + (s[2] << 3);
    s[2] = ((s[2] << 24) | (s[2] >> 40)) + value;
    return value;
}

static double uniform(cpy_input_slot *slot)
{
    return (double)(next64(slot) >> 11) * 0x1.0p-53;
}

static double open_uniform(cpy_input_slot *slot)
{
    return ((double)(next64(slot) >> 12) + 0.5) * 0x1.0p-52;
}

static double standard_normal(cpy_input_slot *slot)
{
    const double u = 1.0 - uniform(slot);
    const double v = uniform(slot);
    return sqrt(-2.0 * log(u)) * cos(6.2831853071795864769 * v);
}

static double gamma_draw(cpy_input_slot *slot, double shape)
{
    if (shape < 1.0)
        return gamma_draw(slot, shape + 1.0) * pow(1.0 - uniform(slot), 1.0 / shape);
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / sqrt(9.0 * d);
    for (;;) {
        const double z = standard_normal(slot);
        const double base = 1.0 + c * z;
        if (base <= 0.0) continue;
        const double v = base * base * base;
        const double u = uniform(slot);
        if (u < 1.0 - 0.0331 * z * z * z * z ||
            log(u) < 0.5 * z * z + d * (1.0 - v + log(v)))
            return d * v;
    }
}

static double poisson_draw(cpy_input_slot *slot, double lambda)
{
    if (lambda < 30.0) {
        const double threshold = exp(-lambda);
        double product = 1.0;
        uint64_t count = 0;
        do {
            count++;
            product *= 1.0 - uniform(slot);
        } while (product > threshold);
        return (double)(count - 1);
    }
    const double b = 0.931 + 2.53 * sqrt(lambda);
    const double a = -0.059 + 0.02483 * b;
    const double inv_alpha = 1.1239 + 1.1328 / (b - 3.4);
    const double vr = 0.9277 - 3.6224 / (b - 2.0);
    for (;;) {
        const double u = uniform(slot) - 0.5;
        const double v = uniform(slot);
        const double us = 0.5 - fabs(u);
        const double k = floor((2.0 * a / us + b) * u + lambda + 0.43);
        if (us >= 0.07 && v <= vr) return k;
        if (k < 0.0 || (us < 0.013 && v > us)) continue;
        if (log(v) + log(inv_alpha) - log(a / (us * us) + b)
            <= -lambda + k * log(lambda) - lgamma(k + 1.0)) return k;
    }
}

void cpy_input_seed(cpy_input_slot *slot, uint64_t seed)
{
    free(slot->history);
    slot->history = NULL;
    slot->history_capacity = 0;
    for (int i = 0; i < 4; ++i)
        slot->stream_state[i] = splitmix64(&seed);
    for (int i = 0; i < 20; ++i) (void)next64(slot);
    slot->cursor = 0;
    slot->status = CPY_INPUT_OK;
}

void cpy_inputs_seed(void *slots, size_t stride, const uint64_t *seeds,
                     uint64_t count)
{
    for (uint64_t i = 0; i < count; ++i)
        cpy_input_seed((cpy_input_slot *)((char *)slots + i * stride), seeds[i]);
}

/* Each sampler has its own call frame. Cheap draws such as Bernoulli and
 * uniform should not pay the stack or register cost of rejection samplers. */
static double exponential(cpy_input_slot *slot)
{
    return -slot->parameters[0] * log(1.0 - uniform(slot));
}

static double normal(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[0] + p[1] * standard_normal(slot);
}

static double scaled_gamma(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[1] * gamma_draw(slot, p[0]);
}

static double lognormal(cpy_input_slot *slot)
{
    return exp(normal(slot));
}

static double weibull(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[1] * pow(-log(1.0 - uniform(slot)), 1.0 / p[0]);
}

static double poisson(cpy_input_slot *slot)
{
    return poisson_draw(slot, slot->parameters[0]);
}

static double triangular(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    const double u = uniform(slot);
    const double width = p[2] - p[0];
    return u < (p[1] - p[0]) / width ?
        p[0] + sqrt(u * width * (p[1] - p[0])) :
        p[2] - sqrt((1.0 - u) * width * (p[2] - p[1]));
}

static double scaled_beta(cpy_input_slot *slot, double a, double b, double low, double width)
{
    const double x = gamma_draw(slot, a);
    const double y = gamma_draw(slot, b);
    return low + width * x / (x + y);
}

static double beta(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return scaled_beta(slot, p[0], p[1], p[2], p[3] - p[2]);
}

static double weighted_pert(cpy_input_slot *slot, double weight)
{
    const double *p = slot->parameters;
    const double width = p[2] - p[0];
    const double a = 1.0 + weight * (p[1] - p[0]) / width;
    const double b = 1.0 + weight * (p[2] - p[1]) / width;
    return scaled_beta(slot, a, b, p[0], width);
}

static double pert(cpy_input_slot *slot)
{
    return weighted_pert(slot, 4.0);
}

static double pert_mod(cpy_input_slot *slot)
{
    return weighted_pert(slot, slot->parameters[3]);
}

static double scaled_uniform(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[0] + (p[1] - p[0]) * uniform(slot);
}

static double logistic(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    const double u = open_uniform(slot);
    return p[0] + p[1] * log(u / (1.0 - u));
}

static double cauchy(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[0] + p[1] * tan(3.14159265358979323846 * (open_uniform(slot) - 0.5));
}

static double erlang(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return (p[1] / p[0]) * gamma_draw(slot, p[0]);
}

static double rayleigh(cpy_input_slot *slot)
{
    return slot->parameters[0] * sqrt(-2.0 * log(open_uniform(slot)));
}

static double bernoulli(cpy_input_slot *slot)
{
    return uniform(slot) < slot->parameters[0] ? 1.0 : 0.0;
}

static double geometric(cpy_input_slot *slot)
{
    return floor(log(open_uniform(slot)) / log1p(-slot->parameters[0])) + 1.0;
}

static double binomial(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    double value = 0.0;
    for (uint64_t i = 0; i < (uint64_t)p[0]; ++i)
        value += uniform(slot) < p[1] ? 1.0 : 0.0;
    return value;
}

static double negative_binomial(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    const double denominator = log1p(-p[1]);
    double value = 0.0;
    for (uint64_t i = 0; i < (uint64_t)p[0]; ++i)
        value += floor(log(open_uniform(slot)) / denominator);
    return value;
}

static double pareto(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[1] / pow(open_uniform(slot), 1.0 / p[0]);
}

static double chi_squared(cpy_input_slot *slot)
{
    return 2.0 * gamma_draw(slot, slot->parameters[0] / 2.0);
}

static double fisher_f(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    const double x = gamma_draw(slot, p[0] / 2.0) * 2.0 / p[0];
    const double y = gamma_draw(slot, p[1] / 2.0) * 2.0 / p[1];
    return x / y;
}

static double student_t(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    const double z = standard_normal(slot);
    return p[1] + p[2] * z / sqrt(2.0 * gamma_draw(slot, p[0] / 2.0) / p[0]);
}

static double dice(cpy_input_slot *slot)
{
    const double *p = slot->parameters;
    return p[0] + floor(uniform(slot) * (p[1] - p[0] + 1.0));
}

static double hypoexponential(cpy_input_slot *slot)
{
    if (slot->data == NULL || slot->length == 0) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    double value = 0.0;
    for (uint64_t i = 0; i < slot->length; ++i)
        value -= slot->data[i] * log(open_uniform(slot));
    return value;
}

/* The last component also covers any rounding gap in the cumulative sum. */
static double weighted_value(cpy_input_slot *slot, double u)
{
    if (slot->data == NULL || slot->length == 0) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    const uint64_t last = slot->length - 1;
    double cumulative = 0.0;
    for (uint64_t i = 0; i < last; ++i) {
        cumulative += slot->data[slot->length + i];
        if (u < cumulative) return slot->data[i];
    }
    return slot->data[last];
}

static double categorical(cpy_input_slot *slot)
{
    return weighted_value(slot, uniform(slot));
}

static double hyperexponential(cpy_input_slot *slot)
{
    /* Draw in stream order. The unit exponential is independent of which
     * mean the mixture selects. */
    const double component = uniform(slot);
    const double unit = -log(open_uniform(slot));
    return weighted_value(slot, component) * unit;
}

typedef double (*sampler)(cpy_input_slot *);

static const sampler samplers[] = {
    [CPY_DIST_EXPONENTIAL] = exponential,
    [CPY_DIST_NORMAL] = normal,
    [CPY_DIST_GAMMA] = scaled_gamma,
    [CPY_DIST_LOGNORMAL] = lognormal,
    [CPY_DIST_WEIBULL] = weibull,
    [CPY_DIST_POISSON] = poisson,
    [CPY_DIST_TRIANGULAR] = triangular,
    [CPY_DIST_PERT] = pert,
    [CPY_DIST_CATEGORICAL] = categorical,
    [CPY_DIST_UNIFORM] = scaled_uniform,
    [CPY_DIST_LOGISTIC] = logistic,
    [CPY_DIST_CAUCHY] = cauchy,
    [CPY_DIST_ERLANG] = erlang,
    [CPY_DIST_BETA] = beta,
    [CPY_DIST_PERT_MOD] = pert_mod,
    [CPY_DIST_RAYLEIGH] = rayleigh,
    [CPY_DIST_BERNOULLI] = bernoulli,
    [CPY_DIST_GEOMETRIC] = geometric,
    [CPY_DIST_BINOMIAL] = binomial,
    [CPY_DIST_NEGATIVE_BINOMIAL] = negative_binomial,
    [CPY_DIST_PARETO] = pareto,
    [CPY_DIST_CHI_SQUARED] = chi_squared,
    [CPY_DIST_F] = fisher_f,
    [CPY_DIST_STUDENT_T] = student_t,
    [CPY_DIST_DICE] = dice,
    [CPY_DIST_HYPEREXPONENTIAL] = hyperexponential,
    [CPY_DIST_HYPOEXPONENTIAL] = hypoexponential,
};

double cpy_sample_distribution(cpy_input_slot *slot)
{
    const uint32_t code = slot->distribution;
    if (code >= sizeof(samplers) / sizeof(*samplers) || !samplers[code]) {
        slot->status = CPY_INPUT_FAILED;
        return NAN;
    }
    return samplers[code](slot);
}
