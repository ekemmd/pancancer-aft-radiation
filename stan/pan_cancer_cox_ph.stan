// ==============================================================================
// CANCER-STRATIFIED PIECEWISE-EXPONENTIAL BAYESIAN COX PROPORTIONAL HAZARDS MODEL
// - Cancer-type-stratified flexible baseline hazard across B quantile intervals
// - Exact log-time Jacobian (+y for events) for apples-to-apples PSIS-LOO vs AFT
// - Exact Bayesian marginalization over missing tumor stages (stage_cat == 2)
// - 4 selectable Gene x Radiation interaction priors (Ridge / Cauchy HS / t4 / Skeptical)
// ==============================================================================

functions {
  // Exact inverse-CDF random number generator for a piecewise-constant hazard
  // Returns simulated log-survival time log(T_years) for posterior predictive checks
  real cox_rng(real eta, row_vector lam, vector cutpoints, vector widths, int B) {
    // Draw unit-exponential cumulative hazard target E ~ Exp(1), then scale by exp(-eta)
    // so that P(T > t) = P(E > H0(t) * exp(eta)) = exp(-H0(t) * exp(eta)) = S(t)
    real U = exponential_rng(1.0) * exp(-eta);

    // Walk through the first B - 1 finite intervals [cutpoints[b], cutpoints[b+1])
    for (b in 1:(B - 1)) {
      real cap = lam[b] * widths[b];  // Cumulative baseline hazard capacity in interval b (lambda_b * width_b)
      if (U <= cap) {
        // Event occurs inside interval b; invert linear cumulative hazard and return log(T)
        return log(fmax(cutpoints[b] + U / lam[b], 1e-4));
      }
      U -= cap;  // Subtract elapsed cumulative hazard capacity and advance to interval b + 1
    }
    // Event occurs in the final open-ended tail interval [cutpoints[B], +inf)
    return log(fmax(cutpoints[B] + U / lam[B], 1e-4));
  }
}

data {
  // Interaction shrinkage prior selector:
  //   1 = Hierarchical Ridge, 2 = Cauchy Regularized Horseshoe,
  //   3 = Hierarchical Student-t4, 4 = Direct Skeptical Normal(0, inter_prior_sd)
  int<lower=1, upper=4> inter_prior;

  // Core cohort and design-matrix dimensions
  int<lower=1> N;                           // Total number of patients
  int<lower=1> M;                           // Number of genomic features (genes, pathways, PCs, or kPCs)
  int<lower=1> J;                           // Total number of TCGA cancer types
  int<lower=1> J_staged;                    // Number of cancer types that use I-IV staging
  int<lower=1> P_age;                       // Number of Age 4-knot Harrell RCS basis columns (3)
  int<lower=1> P_cov;                       // Number of clinical + Keller (2014) C x RT covariate columns

  // Piecewise-constant baseline hazard grid (B event-time quantile intervals)
  int<lower=2> B;                           // Number of time intervals (default B = 8)
  vector[B] cutpoints;                      // Left edges of intervals in years: [0, s_1, ..., s_{B-1}]
  vector<lower=0>[B - 1] widths;            // Widths of the first B - 1 finite intervals in years
  array[N] int<lower=1, upper=B> interval_idx;  // Interval b containing patient n's observed/censored time
  matrix<lower=0>[N, B] exposure;           // Exact time at risk (years) patient n spent inside each interval b

  // Predictors and prior scaling vectors
  matrix[N, M] X_feat;                      // Standardized genomic feature matrix (within-cancer z-scores)
  vector<lower=0>[M] prior_scale_mult;      // Differential prior multiplier (1.0 linear, 0.5 nonlinear RCS bends)
  vector<lower=0, upper=1>[N] radiation;    // Documented radiotherapy indicator (0 = NO, 1 = YES)
  matrix[N, P_age] X_age;                   // Orthogonalized 4-knot Harrell RCS basis for age at diagnosis
  matrix[N, P_cov] X_cov;                   // Clinical covariates + Keller (2014) Covariate x RT controls
  vector<lower=0>[P_cov] cov_prior_sd;      // Prior standard deviation for each clinical covariate

  // Right-censored survival outcome and tumor-type index
  vector[N] y;                              // Exact log-survival time log(T_years) (used for log-time Jacobian)
  array[N] int<lower=0, upper=1> event;     // Event indicator (1 = PFI/OS event, 0 = right-censored)
  array[N] int<lower=1, upper=J> cancer_idx;  // Cancer type index j in {1, ..., J}

  // Three-way tumor stage metadata:
  //   stage_cat == 0: structurally non-staged cancer (e.g., GBM, LGG)
  //   stage_cat == 1: known stage I-IV
  //   stage_cat == 2: missing stage in a staged cancer (Bayesian marginalization over pi_stage)
  array[N] int<lower=0, upper=2> stage_cat;
  array[N] int<lower=0, upper=4> stage;     // Observed stage 1..4 (or 0 if N/A or missing)
  array[J] int<lower=0, upper=J_staged> staged_cancer_map;  // Maps cancer j -> staged index 1..J_staged (or 0)
  array[J_staged, 4] int<lower=0> stage_counts;  // Observed stage I-IV counts per staged cancer (multinomial sufficient stats)

  // Partitioned index sets for fully vectorized deterministic-stage likelihood evaluation
  int<lower=0> N_det_obs;                   // Count of deterministic-stage patients with observed events
  array[N_det_obs] int<lower=1, upper=N> idx_det_obs;
  int<lower=0> N_det_cens;                  // Count of deterministic-stage right-censored patients
  array[N_det_cens] int<lower=1, upper=N> idx_det_cens;
  int<lower=0> N_latent;                    // Count of missing-stage patients in staged cancers (latent stage)
  array[N_latent] int<lower=1, upper=N> idx_latent;

  // Interaction prior hyperparameters
  real<lower=0> inter_prior_sd;             // Per-gene skeptical prior SD (inter_prior == 4)
  real<lower=0> p0;                         // Expected number of active interactions (Cauchy Horseshoe)
  real<lower=0> slab_scale;                 // Regularizing slab scale for Horseshoe
  real<lower=1> slab_df;                    // Regularizing slab degrees of freedom (Student-t slab)
  real<lower=1> N_eff_inter;                // Effective irradiated event count (information scale for Horseshoe)
}

transformed data {
  // Precompute element-wise interaction design matrix (X_feat .* radiation) once for fast BLAS products
  matrix[N, M] X_feat_rad = diag_pre_multiply(radiation, X_feat);

  // Precomputed constants for Horseshoe and variance-normalized Ridge/Student-t scaling
  real slab_scale_sq = square(slab_scale);
  real half_slab_df = 0.5 * slab_df;
  real inv_sqrt_N_eff = 1.0 / sqrt(N_eff_inter);
  real inv_sqrt_M = inv_sqrt(1.0 * M);      // 1/sqrt(M) prevents total linear-predictor variance growing with M
  real p0_ratio = (M > p0) ? (p0 / (M - p0)) : 1.0;

  // Shift stage values 0..4 -> 1..5 to index Stan's 1-based stage_pos vector
  array[N] int<lower=1, upper=5> stage_lookup;
  for (n in 1:N) stage_lookup[n] = stage[n] + 1;
}

parameters {
  // Stratified piecewise baseline log-hazard parameters (non-centered for smooth HMC geometry)
  real mu_log_h0_raw;                       // Raw global baseline log-hazard intercept in interval 1
  real<lower=0> tau_rw_raw;                 // Raw SD of random-walk increments across time intervals
  vector[B - 1] z_rw;                       // Standard-normal random-walk increments across intervals 2..B
  real<lower=0> tau_h0_shape_raw;           // Raw SD of cancer-specific time-varying hazard shape deviations
  matrix[J, B] z_h0_shape;                  // Standard-normal shape deviations per cancer j and interval b

  // Bivariate hierarchical cancer baseline hazard offset & cancer-specific radiation log-HR
  real mu_rad_raw;                          // Raw pan-cancer average radiation log-HR
  vector<lower=0>[2] tau_cancer_raw;        // Raw SDs of [cancer baseline log-hazard, cancer RT log-HR]
  cholesky_factor_corr[2] L_cancer;         // Cholesky factor of 2x2 correlation between baseline risk & RT slope
  matrix[2, J] z_cancer;                    // Standard-normal latent factors for the J cancer types

  // Clinical & monotonic ordinal stage log-HR parameters (positive = higher hazard / worse prognosis)
  vector[P_age] beta_age_raw;               // Raw age RCS coefficients
  vector[P_cov] beta_cov_raw;               // Raw clinical + Keller C x RT covariate coefficients
  real beta_stage_raw;                      // Raw Stage IV vs. Stage I log-HR main effect
  real beta_stage_rad_raw;                  // Raw Stage x Radiation interaction log-HR
  simplex[3] delta_stage;                   // Monotonic step proportions (I->II, II->III, III->IV; sums to 1)
  array[J_staged] simplex[4] pi_stage;      // Cancer-specific Stage I-IV probability vectors

  // Feature main effects & Gene x Radiation interaction shrinkage parameters
  real<lower=0> tau_feat_raw;               // Raw hierarchical SD for genomic main effects
  vector[M] z_feat;                         // Standard-normal latent main effects
  vector[M] z_inter;                        // Standard-normal latent interaction effects
  real<lower=0> tau_inter_raw;              // Raw global interaction scale (Ridge / Horseshoe / Student-t4)
  vector<lower=0>[M] lambda_inter;          // Per-feature local scale (Horseshoe Cauchy or Student-t4 Inv-Gamma)
  real<lower=0> caux_inter;                 // Regularized Horseshoe slab auxiliary variance scale
}

transformed parameters {
  // Smooth affine rescaling keeps initial linear predictor eta in [-2, +2] so exp(eta) never overflows at warmup
  real mu_log_h0 = -1.5 + 0.5 * mu_log_h0_raw;
  real<lower=0> tau_rw = 0.2 * tau_rw_raw;
  real<lower=0> tau_h0_shape = 0.2 * tau_h0_shape_raw;
  real mu_rad = 0.25 * mu_rad_raw;
  vector<lower=0>[2] tau_cancer = 0.25 * tau_cancer_raw;
  real beta_stage = 0.5 + 0.25 * beta_stage_raw;
  real beta_stage_rad = 0.25 * beta_stage_rad_raw;
  real<lower=0> tau_feat = 0.25 * tau_feat_raw;
  real<lower=0> tau_inter = 0.25 * tau_inter_raw;

  vector[P_age] beta_age;
  vector[P_cov] beta_cov = (0.4 * cov_prior_sd) .* beta_cov_raw;

  // Construct global random-walk log-baseline hazard curve across intervals 1..B
  vector[B] global_log_h0;
  vector[J] alpha_j;                        // Zero-centered cancer-type baseline log-hazard offsets
  vector[J] beta_rad_j;                     // Cancer-type-specific radiation log-HRs (partially pooled around mu_rad)
  matrix[J, B] log_lambda;                  // Stratified log baseline hazard per cancer j and interval b
  matrix<lower=0>[J, B] lambda;             // Stratified positive baseline hazard rate (events/year)
  vector[5] stage_pos;                      // Centered monotonic stage score in [-0.5, +0.5] (0 for non-staged)

  // Differentially-penalized, variance-normalized genomic main effects
  vector[M] beta_feat = (tau_feat * inv_sqrt_M * prior_scale_mult) .* z_feat;
  vector[M] beta_inter;                     // Genomic x Radiation interaction log-HRs

  // Age RCS coefficients (stronger shrinkage on nonlinear bends 2..P_age)
  beta_age[1] = 0.2 * beta_age_raw[1];
  if (P_age > 1) beta_age[2:P_age] = 0.1 * beta_age_raw[2:P_age];

  global_log_h0[1] = mu_log_h0;
  for (b in 2:B) global_log_h0[b] = global_log_h0[b - 1] + tau_rw * z_rw[b - 1];

  // Correlated bivariate cancer-type random effects
  {
    matrix[2, J] cancer_eff = diag_pre_multiply(tau_cancer, L_cancer) * z_cancer;
    alpha_j = cancer_eff[1]';
    beta_rad_j = mu_rad + cancer_eff[2]';
  }
  for (j in 1:J) {
    for (b in 1:B) log_lambda[j, b] = global_log_h0[b] + alpha_j[j] + tau_h0_shape * z_h0_shape[j, b];
  }
  lambda = exp(log_lambda);

  // Centered monotonic ordinal stage positions (Stage IV - Stage I = 1.0 unit -> total shift == beta_stage)
  stage_pos[1] = 0.0;                       // Structurally non-staged cancer (no stage shift)
  stage_pos[2] = -0.5;                      // Stage I
  stage_pos[3] = delta_stage[1] - 0.5;      // Stage II
  stage_pos[4] = delta_stage[1] + delta_stage[2] - 0.5;  // Stage III
  stage_pos[5] = 0.5;                       // Stage IV

  // Construct interaction log-HRs under the selected prior architecture
  if (inter_prior == 1) {
    // 1. Variance-normalized Hierarchical Bayesian Ridge
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* z_inter;
  } else if (inter_prior == 2) {
    // 2. True Cauchy Regularized (Finnish) Horseshoe (Piironen & Vehtari, 2017)
    real tau0 = p0_ratio * inv_sqrt_N_eff;
    real t_tau = tau0 * tau_inter_raw;
    real c2 = slab_scale_sq * caux_inter;
    vector[M] lsq = square(lambda_inter);
    vector[M] l_tilde = sqrt(c2 * lsq ./ (c2 + square(t_tau) * lsq));
    beta_inter = z_inter .* ((t_tau * prior_scale_mult) .* l_tilde);
  } else if (inter_prior == 3) {
    // 3. Heavy-tailed Hierarchical Student-t4 (normal scale-mixture with Inv-Gamma(2, 2))
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* (z_inter .* sqrt(lambda_inter));
  } else {
    // 4. Direct clinically calibrated skeptical prior: N(0, inter_prior_sd) per interaction
    beta_inter = (inter_prior_sd * prior_scale_mult) .* z_inter;
  }
}

model {
  // Priors on stratified baseline hazard curve & cancer-specific shape variation
  mu_log_h0_raw ~ normal(0.0, 3.0);         // => mu_log_h0 ~ N(-1.5, 1.5)
  tau_rw_raw ~ normal(0.0, 2.5);            // => tau_rw ~ half-N(0, 0.5)
  z_rw ~ std_normal();
  tau_h0_shape_raw ~ normal(0.0, 2.5);      // => tau_h0_shape ~ half-N(0, 0.5)
  to_vector(z_h0_shape) ~ std_normal();

  // Weakly informative priors on radiation treatment main effect & cross-cancer hierarchy
  mu_rad_raw ~ normal(0.0, 3.0);            // => mu_rad ~ N(0, 0.75)
  tau_cancer_raw ~ normal(0.0, 4.0);        // => tau_cancer ~ half-N(0, 1.0)
  L_cancer ~ lkj_corr_cholesky(2.0);        // Mildly regularizes 2x2 correlation away from +-1
  to_vector(z_cancer) ~ std_normal();

  // Priors on clinical covariates, stage effect & cancer-specific observed stage distributions
  beta_age_raw ~ normal(0.0, 2.5);
  beta_cov_raw ~ normal(0.0, 2.5);          // => beta_cov ~ N(0, cov_prior_sd)
  beta_stage_raw ~ normal(0.0, 4.0);        // => beta_stage ~ N(0.5, 1.0)
  beta_stage_rad_raw ~ normal(0.0, 2.0);    // => beta_stage_rad ~ N(0, 0.5)
  delta_stage ~ dirichlet(rep_vector(2.0, 3));  // Encourages balanced monotonic stage steps
  for (js in 1:J_staged) {
    pi_stage[js] ~ dirichlet(rep_vector(1.0, 4));
    stage_counts[js] ~ multinomial(pi_stage[js]);  // Updates stage distribution using observed counts
  }

  // Priors on genomic main effects & Gene x Radiation interactions
  tau_feat_raw ~ normal(0.0, 4.0);
  z_feat ~ std_normal();
  z_inter ~ std_normal();

  if (inter_prior == 1) {
    tau_inter_raw ~ normal(0.0, 4.0);
    lambda_inter ~ normal(0.0, 1.0);        // Unused auxiliary variables given smooth dummy unit priors
    caux_inter ~ normal(0.0, 1.0);
  } else if (inter_prior == 2) {
    lambda_inter ~ cauchy(0.0, 1.0);        // Heavy-tailed half-Cauchy local scales
    tau_inter_raw ~ cauchy(0.0, 1.0);       // Half-Cauchy global scale
    caux_inter ~ inv_gamma(half_slab_df, half_slab_df);  // Regularizing Student-t slab
  } else if (inter_prior == 3) {
    tau_inter_raw ~ normal(0.0, 4.0);
    lambda_inter ~ inv_gamma(2.0, 2.0);     // Inv-Gamma(nu/2, nu/2) yields exact Student-t(df=4)
    caux_inter ~ normal(0.0, 1.0);
  } else {
    tau_inter_raw ~ normal(0.0, 1.0);
    lambda_inter ~ normal(0.0, 1.0);
    caux_inter ~ normal(0.0, 1.0);
  }

  // Vectorized Cox PH linear predictor (log-hazard ratio relative to cancer baseline)
  vector[N] eta_base = beta_rad_j[cancer_idx] .* radiation
                     + X_age * beta_age
                     + X_cov * beta_cov
                     + X_feat * beta_feat
                     + X_feat_rad * beta_inter;
  vector[N] stage_coef = beta_stage + beta_stage_rad * radiation;
  vector[N] eta_det = eta_base + stage_coef .* stage_pos[stage_lookup];
  vector[N] exp_eta_det = exp(eta_det);

  // Instantaneous log-baseline hazard at T_n and cumulative baseline hazard H0_n = sum_b(exposure_nb * lambda_jb)
  vector[N] log_h0_n;
  for (n in 1:N) log_h0_n[n] = log_lambda[cancer_idx[n], interval_idx[n]];
  vector[N] H0_n = rows_dot_product(exposure, lambda[cancer_idx]);

  // Exact full log-likelihood on y = log(T) scale (+y[n] Jacobian for uncensored deaths matches AFT scale!)
  if (N_det_obs > 0) {
    target += sum(log_h0_n[idx_det_obs] + eta_det[idx_det_obs]
                  - H0_n[idx_det_obs] .* exp_eta_det[idx_det_obs]
                  + y[idx_det_obs]);
  }
  // Right-censored log-survival contribution: log S(T_n) = -H0_n * exp(eta_n)
  if (N_det_cens > 0) {
    target += -sum(H0_n[idx_det_cens] .* exp_eta_det[idx_det_cens]);
  }

  // Exact Bayesian marginalization over missing stages via log_sum_exp across Stages I-IV
  if (N_latent > 0) {
    array[J_staged] vector[4] log_pi_stage;
    for (js in 1:J_staged) log_pi_stage[js] = log(pi_stage[js]);
    for (i in 1:N_latent) {
      int n = idx_latent[i];
      int js = staged_cancer_map[cancer_idx[n]];
      real sc_n = stage_coef[n];
      vector[4] lp_s;
      for (s in 1:4) {
        real eta_s = eta_base[n] + sc_n * stage_pos[s + 1];
        lp_s[s] = log_pi_stage[js][s]
                + ((event[n] == 1)
                   ? (log_h0_n[n] + eta_s - H0_n[n] * exp(eta_s) + y[n])
                   : (-H0_n[n] * exp(eta_s)));
      }
      target += log_sum_exp(lp_s);
    }
  }
}

generated quantities {
  real rho_alpha_rad = L_cancer[2, 1];      // Posterior correlation between cancer baseline risk & RT log-HR
  vector[M] kappa_inter;                    // Piironen-Vehtari shrinkage factor (0 = unshrunk, 1 = fully shrunk)
  real m_eff_inter;                         // Effective number of nonzero interactions: sum(1 - kappa)
  vector[N] log_lik;                        // Exact pointwise log-likelihood on y = log(T) scale for PSIS-LOO
  vector[N] mu_pred;                        // Negated log-hazard risk score (higher = longer survival for C-index)
  vector[N] y_rep;                          // Exact posterior predictive log-survival draws for survival PPC

  // Compute per-feature shrinkage factor kappa_inter and effective nonzero count m_eff_inter
  if (inter_prior == 1) {
    vector[M] eff_var = square(tau_inter * inv_sqrt_M * prior_scale_mult);
    kappa_inter = inv(1.0 + N_eff_inter * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else if (inter_prior == 2) {
    real tau0 = p0_ratio * inv_sqrt_N_eff;
    real t_tau = tau0 * tau_inter_raw;
    real c2 = slab_scale_sq * caux_inter;
    vector[M] lsq = square(lambda_inter);
    vector[M] ltsq = (c2 * lsq) ./ (c2 + square(t_tau) * lsq);
    kappa_inter = inv(1.0 + N_eff_inter * square(t_tau * prior_scale_mult) .* ltsq);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else if (inter_prior == 3) {
    vector[M] eff_var = square(tau_inter * inv_sqrt_M * prior_scale_mult) .* lambda_inter;
    kappa_inter = inv(1.0 + N_eff_inter * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else {
    vector[M] eff_var = square(inter_prior_sd * prior_scale_mult);
    kappa_inter = inv(1.0 + N_eff_inter * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  }

  // Pointwise log-likelihood (exact match to model block) & posterior predictive survival simulation
  {
    vector[N] eta_base = beta_rad_j[cancer_idx] .* radiation
                       + X_age * beta_age
                       + X_cov * beta_cov
                       + X_feat * beta_feat
                       + X_feat_rad * beta_inter;
    vector[N] stage_coef = beta_stage + beta_stage_rad * radiation;
    vector[N] log_h0_n;
    for (n in 1:N) log_h0_n[n] = log_lambda[cancer_idx[n], interval_idx[n]];
    vector[N] H0_n = rows_dot_product(exposure, lambda[cancer_idx]);

    array[J_staged] vector[4] log_pi_stage;
    for (js in 1:J_staged) log_pi_stage[js] = log(pi_stage[js]);

    for (n in 1:N) {
      int j = cancer_idx[n];
      real sc_n = stage_coef[n];
      if (stage_cat[n] == 2) {
        int js = staged_cancer_map[j];
        vector[4] lp_s;
        for (s in 1:4) {
          real eta_s = eta_base[n] + sc_n * stage_pos[s + 1];
          lp_s[s] = log_pi_stage[js][s]
                  + ((event[n] == 1)
                     ? (log_h0_n[n] + eta_s - H0_n[n] * exp(eta_s) + y[n])
                     : (-H0_n[n] * exp(eta_s)));
        }
        log_lik[n] = log_sum_exp(lp_s);
        mu_pred[n] = -(alpha_j[j] + eta_base[n] + sc_n * dot_product(pi_stage[js], stage_pos[2:5]));
        int s_rep = categorical_rng(pi_stage[js]);
        y_rep[n] = cox_rng(eta_base[n] + sc_n * stage_pos[s_rep + 1], lambda[j], cutpoints, widths, B);
      } else {
        real eta_n = eta_base[n] + sc_n * stage_pos[stage_lookup[n]];
        log_lik[n] = (event[n] == 1)
          ? (log_h0_n[n] + eta_n - H0_n[n] * exp(eta_n) + y[n])
          : (-H0_n[n] * exp(eta_n));
        mu_pred[n] = -(alpha_j[j] + eta_n);
        y_rep[n] = cox_rng(eta_n, lambda[j], cutpoints, widths, B);
      }
    }
  }
}
