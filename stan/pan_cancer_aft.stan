// ==============================================================================
// MULTI-FAMILY HIERARCHICAL RIGHT-CENSORED ACCELERATED FAILURE TIME (AFT) MODEL
// - Supports Log-Normal (1), Weibull (2), and Log-Logistic (3) on y = log(T_years)
// - Bivariate hierarchical cancer intercepts & RT slopes + heteroscedastic sigma_j
// - 4-knot Harrell RCS on Age + centered monotonic stage + exact missing-stage marginalization
// - 4 selectable Gene x Radiation interaction priors (Ridge / Cauchy HS / t4 / Skeptical)
// ==============================================================================

functions {
  // Vectorized log-density for uncensored events on log-survival scale y = log(T_years)
  real aft_lpdf_vec(vector y, vector mu, vector sigma, int family) {
    if (family == 1) return normal_lpdf(y | mu, sigma);                     // Log-Normal AFT
    if (family == 2) {                                                      // Weibull AFT (Gumbel-min on log T)
      vector[rows(y)] z = (y - mu) ./ sigma;
      return sum(-log(sigma) + z - exp(z));
    }
    return logistic_lpdf(y | mu, sigma);                                    // Log-Logistic AFT
  }

  // Vectorized log-survival function log S(y) for right-censored patients
  real aft_lccdf_vec(vector y, vector mu, vector sigma, int family) {
    if (family == 1) return normal_lccdf(y | mu, sigma);
    if (family == 2) return -sum(exp((y - mu) ./ sigma));
    return logistic_lccdf(y | mu, sigma);
  }

  // Pointwise log-likelihood contribution (used inside latent-stage marginalization & generated quantities)
  real aft_pointwise_ll(real y, real mu, real sigma, int event, int family) {
    if (family == 1) return (event == 1) ? normal_lpdf(y | mu, sigma) : normal_lccdf(y | mu, sigma);
    if (family == 2) {
      real z = (y - mu) / sigma;
      return (event == 1) ? (-log(sigma) + z - exp(z)) : (-exp(z));
    }
    return (event == 1) ? logistic_lpdf(y | mu, sigma) : logistic_lccdf(y | mu, sigma);
  }

  // Posterior predictive draw on log-survival scale y_rep = log(T_rep)
  real aft_rng(real mu, real sigma, int family) {
    if (family == 1) return normal_rng(mu, sigma);
    if (family == 2) return mu + sigma * log(exponential_rng(1.0));         // Exact Gumbel-min draw
    return logistic_rng(mu, sigma);
  }
}

data {
  int<lower=1, upper=3> family;             // 1=LogNormal, 2=Weibull, 3=LogLogistic
  int<lower=1, upper=4> inter_prior;        // 1=Ridge, 2=Cauchy HS, 3=Student-t4, 4=Skeptical N(0, inter_prior_sd)
  int<lower=1> N;                           // Total number of patients
  int<lower=1> M;                           // Number of genomic features (genes, pathways, PCs, or kPCs)
  int<lower=1> J;                           // Number of TCGA cancer types
  int<lower=1> J_staged;                    // Number of cancer types using I-IV staging
  int<lower=1> P_age;                       // Age Harrell RCS basis columns (3)
  int<lower=1> P_cov;                       // Clinical + Keller (2014) C x RT covariate columns

  matrix[N, M] X_feat;                      // Within-cancer standardized genomic feature matrix
  vector<lower=0>[M] prior_scale_mult;      // 1.0 for linear terms, 0.5 for nonlinear Harrell RCS bends
  vector<lower=0, upper=1>[N] radiation;    // Documented radiation therapy indicator (0 = NO, 1 = YES)
  matrix[N, P_age] X_age;                   // Orthogonalized 4-knot Harrell RCS basis for age
  matrix[N, P_cov] X_cov;                   // Clinical covariates + Keller C x RT controls
  vector<lower=0>[P_cov] cov_prior_sd;      // Prior SD per clinical covariate

  vector[N] y;                              // Exact log-survival time log(T_years)
  array[N] int<lower=0, upper=1> event;     // Event indicator (1 = event, 0 = right-censored)
  array[N] int<lower=1, upper=J> cancer_idx;

  // Stage metadata: 0 = non-staged cancer, 1 = observed Stage I-IV, 2 = missing stage in staged cancer
  array[N] int<lower=0, upper=2> stage_cat;
  array[N] int<lower=0, upper=4> stage;
  array[J] int<lower=0, upper=J_staged> staged_cancer_map;
  array[J_staged, 4] int<lower=0> stage_counts;

  // Partitioned deterministic-stage observed/censored indices and latent-stage indices
  int<lower=0> N_det_obs;
  array[N_det_obs] int<lower=1, upper=N> idx_det_obs;
  int<lower=0> N_det_cens;
  array[N_det_cens] int<lower=1, upper=N> idx_det_cens;
  int<lower=0> N_latent;
  array[N_latent] int<lower=1, upper=N> idx_latent;

  real<lower=0> inter_prior_sd;             // Per-gene skeptical prior SD (inter_prior == 4)
  real<lower=0> p0;                         // Expected active interactions (Cauchy Horseshoe)
  real<lower=0> slab_scale;                 // Regularizing slab SD
  real<lower=1> slab_df;                    // Slab degrees of freedom
  real<lower=1> N_eff_inter;                // Effective irradiated event count
}

transformed data {
  matrix[N, M] X_feat_rad = diag_pre_multiply(radiation, X_feat);  // Precomputed interaction matrix
  real slab_scale_sq = square(slab_scale);
  real half_slab_df = 0.5 * slab_df;
  real inv_sqrt_N_eff = 1.0 / sqrt(N_eff_inter);
  real inv_sqrt_M = inv_sqrt(1.0 * M);      // Variance-normalizing 1/sqrt(M) factor
  real p0_ratio = (M > p0) ? (p0 / (M - p0)) : 1.0;

  // Exact family-specific error SD multiplier for consistent Horseshoe calibration
  real family_sd_mult = (family == 1) ? 1.0
                      : ((family == 2) ? (pi() / sqrt(6.0)) : (pi() / sqrt(3.0)));
  array[N] int<lower=1, upper=5> stage_lookup;
  for (n in 1:N) stage_lookup[n] = stage[n] + 1;
}

parameters {
  // Bivariate hierarchical cancer intercepts & RT slopes (positive = longer survival / Time Ratio > 1)
  real mu_alpha;                            // Pan-cancer average baseline log-survival time
  real mu_rad;                              // Pan-cancer average radiation log-Time-Ratio
  vector<lower=0>[2] tau_cancer;            // Cross-cancer SDs for [baseline intercept, RT slope]
  cholesky_factor_corr[2] L_cancer;         // Cholesky correlation between baseline survival & RT slope
  matrix[2, J] z_cancer;                    // Standard-normal non-centered cancer factors

  // Heteroscedastic cancer-specific AFT dispersion scale sigma_j
  real mu_log_sigma;                        // Global mean log residual scale
  real<lower=0> tau_log_sigma;              // Cross-cancer SD of log residual scale
  vector[J] z_log_sigma;                    // Non-centered cancer scale offsets

  // Clinical fixed effects & monotonic stage shift (positive = longer survival)
  vector[P_age] beta_age_raw;
  vector[P_cov] beta_cov_raw;
  real beta_stage;                          // Stage IV vs. Stage I log-Time-Ratio main effect
  real beta_stage_rad;                      // Stage x Radiation interaction log-Time-Ratio
  simplex[3] delta_stage;                   // Monotonic ordinal stage step proportions
  array[J_staged] simplex[4] pi_stage;      // Cancer-specific Stage I-IV probabilities

  // Genomic main effects & Gene x Radiation interaction shrinkage parameters
  real<lower=0> tau_feat;
  vector[M] z_feat;
  vector[M] z_inter;
  real<lower=0> tau_inter;
  vector<lower=0>[M] lambda_inter;
  real<lower=0> caux_inter;
}

transformed parameters {
  vector[J] alpha_j;                        // Cancer-specific baseline log-survival intercepts
  vector[J] beta_rad_j;                     // Cancer-specific radiation log-Time-Ratios
  vector<lower=0>[J] sigma_j;               // Cancer-specific AFT residual scales
  real<lower=0> sigma_global = exp(mu_log_sigma) * family_sd_mult;
  vector[5] stage_pos;

  vector[P_age] beta_age;
  vector[P_cov] beta_cov = cov_prior_sd .* beta_cov_raw;
  vector[M] beta_feat = (tau_feat * inv_sqrt_M * prior_scale_mult) .* z_feat;
  vector[M] beta_inter;

  beta_age[1] = 0.25 * beta_age_raw[1];
  if (P_age > 1) beta_age[2:P_age] = 0.15 * beta_age_raw[2:P_age];

  {
    matrix[2, J] cancer_eff = diag_pre_multiply(tau_cancer, L_cancer) * z_cancer;
    alpha_j = mu_alpha + cancer_eff[1]';
    beta_rad_j = mu_rad + cancer_eff[2]';
  }
  sigma_j = exp(mu_log_sigma + 0.25 * tau_log_sigma * z_log_sigma);

  stage_pos[1] = 0.0;
  stage_pos[2] = -0.5;
  stage_pos[3] = delta_stage[1] - 0.5;
  stage_pos[4] = delta_stage[1] + delta_stage[2] - 0.5;
  stage_pos[5] = 0.5;

  if (inter_prior == 1) {
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* z_inter;
  } else if (inter_prior == 2) {
    real tau0 = p0_ratio * sigma_global * inv_sqrt_N_eff;
    real t_tau = tau0 * tau_inter;
    real c2 = slab_scale_sq * caux_inter;
    vector[M] lsq = square(lambda_inter);
    vector[M] l_tilde = sqrt(c2 * lsq ./ (c2 + square(t_tau) * lsq));
    beta_inter = z_inter .* ((t_tau * prior_scale_mult) .* l_tilde);
  } else if (inter_prior == 3) {
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* (z_inter .* sqrt(lambda_inter));
  } else {
    beta_inter = (inter_prior_sd * prior_scale_mult) .* z_inter;
  }
}

model {
  // Weakly informative clinical & hierarchical priors
  mu_alpha ~ normal(1.0, 1.5);
  mu_rad ~ normal(0.0, 0.75);
  tau_cancer ~ normal(0.0, 1.0);
  L_cancer ~ lkj_corr_cholesky(2.0);
  to_vector(z_cancer) ~ std_normal();

  mu_log_sigma ~ normal(0.0, 0.75);
  tau_log_sigma ~ normal(0.0, 2.0);
  z_log_sigma ~ std_normal();

  beta_age_raw ~ normal(0.0, 2.0);
  beta_cov_raw ~ std_normal();
  beta_stage ~ normal(-0.5, 1.0);
  beta_stage_rad ~ normal(0.0, 0.5);
  delta_stage ~ dirichlet(rep_vector(2.0, 3));
  for (js in 1:J_staged) {
    pi_stage[js] ~ dirichlet(rep_vector(1.0, 4));
    stage_counts[js] ~ multinomial(pi_stage[js]);
  }

  tau_feat ~ normal(0.0, 1.5);
  z_feat ~ std_normal();
  z_inter ~ std_normal();

  if (inter_prior == 1) {
    tau_inter ~ normal(0.0, 1.0);
    lambda_inter ~ normal(0.0, 1.0);
    caux_inter ~ normal(0.0, 1.0);
  } else if (inter_prior == 2) {
    lambda_inter ~ cauchy(0.0, 1.0);
    tau_inter ~ cauchy(0.0, 1.0);
    caux_inter ~ inv_gamma(half_slab_df, half_slab_df);
  } else if (inter_prior == 3) {
    tau_inter ~ normal(0.0, 1.0);
    lambda_inter ~ inv_gamma(2.0, 2.0);
    caux_inter ~ normal(0.0, 1.0);
  } else {
    tau_inter ~ normal(0.0, 1.0);
    lambda_inter ~ normal(0.0, 1.0);
    caux_inter ~ normal(0.0, 1.0);
  }

  // Vectorized AFT linear predictor on log-time scale
  vector[N] mu_base = alpha_j[cancer_idx]
                    + beta_rad_j[cancer_idx] .* radiation
                    + X_age * beta_age
                    + X_cov * beta_cov
                    + X_feat * beta_feat
                    + X_feat_rad * beta_inter;
  vector[N] sigma_obs = sigma_j[cancer_idx];
  vector[N] stage_coef = beta_stage + beta_stage_rad * radiation;
  vector[N] mu_det = mu_base + stage_coef .* stage_pos[stage_lookup];

  // Vectorized right-censored AFT likelihood for deterministic-stage patients
  if (N_det_obs > 0) target += aft_lpdf_vec(y[idx_det_obs], mu_det[idx_det_obs], sigma_obs[idx_det_obs], family);
  if (N_det_cens > 0) target += aft_lccdf_vec(y[idx_det_cens], mu_det[idx_det_cens], sigma_obs[idx_det_cens], family);

  // Exact Bayesian marginalization over missing stages
  if (N_latent > 0) {
    array[J_staged] vector[4] log_pi_stage;
    for (js in 1:J_staged) log_pi_stage[js] = log(pi_stage[js]);
    for (i in 1:N_latent) {
      int n = idx_latent[i];
      int js = staged_cancer_map[cancer_idx[n]];
      real sig_n = sigma_obs[n];
      real sc_n = stage_coef[n];
      vector[4] lp_s;
      for (s in 1:4) {
        lp_s[s] = log_pi_stage[js][s] + aft_pointwise_ll(y[n], mu_base[n] + sc_n * stage_pos[s + 1], sig_n, event[n], family);
      }
      target += log_sum_exp(lp_s);
    }
  }
}

generated quantities {
  real rho_alpha_rad = L_cancer[2, 1];      // Correlation between cancer baseline survival & RT Time Ratio
  vector[M] kappa_inter;                    // Piironen-Vehtari shrinkage factor (0 = unshrunk, 1 = fully shrunk)
  real m_eff_inter;                         // Effective number of nonzero interactions
  vector[N] log_lik;                        // Exact pointwise log-likelihood for PSIS-LOO
  vector[N] mu_pred;                        // Expected log-survival time (used for Harrell's C-index)
  vector[N] y_rep;                          // Posterior predictive uncensored log-survival draws for PPC

  if (inter_prior == 1) {
    vector[M] eff_var = square(tau_inter * inv_sqrt_M * prior_scale_mult);
    kappa_inter = inv(1.0 + (N_eff_inter / square(sigma_global)) * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else if (inter_prior == 2) {
    real tau0 = p0_ratio * sigma_global * inv_sqrt_N_eff;
    real t_tau = tau0 * tau_inter;
    real c2 = slab_scale_sq * caux_inter;
    vector[M] lsq = square(lambda_inter);
    vector[M] ltsq = (c2 * lsq) ./ (c2 + square(t_tau) * lsq);
    kappa_inter = inv(1.0 + (N_eff_inter / square(sigma_global)) * square(t_tau * prior_scale_mult) .* ltsq);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else if (inter_prior == 3) {
    vector[M] eff_var = square(tau_inter * inv_sqrt_M * prior_scale_mult) .* lambda_inter;
    kappa_inter = inv(1.0 + (N_eff_inter / square(sigma_global)) * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  } else {
    vector[M] eff_var = square(inter_prior_sd * prior_scale_mult);
    kappa_inter = inv(1.0 + (N_eff_inter / square(sigma_global)) * eff_var);
    m_eff_inter = sum(1.0 - kappa_inter);
  }

  {
    vector[N] mu_base = alpha_j[cancer_idx]
                      + beta_rad_j[cancer_idx] .* radiation
                      + X_age * beta_age
                      + X_cov * beta_cov
                      + X_feat * beta_feat
                      + X_feat_rad * beta_inter;
    vector[N] sigma_obs = sigma_j[cancer_idx];
    vector[N] stage_coef = beta_stage + beta_stage_rad * radiation;
    array[J_staged] vector[4] log_pi_stage;
    for (js in 1:J_staged) log_pi_stage[js] = log(pi_stage[js]);

    for (n in 1:N) {
      real sig_n = sigma_obs[n];
      real sc_n = stage_coef[n];
      if (stage_cat[n] == 2) {
        int js = staged_cancer_map[cancer_idx[n]];
        vector[4] lp_s;
        for (s in 1:4) lp_s[s] = log_pi_stage[js][s] + aft_pointwise_ll(y[n], mu_base[n] + sc_n * stage_pos[s + 1], sig_n, event[n], family);
        log_lik[n] = log_sum_exp(lp_s);
        mu_pred[n] = mu_base[n] + sc_n * dot_product(pi_stage[js], stage_pos[2:5]);
        int s_rep = categorical_rng(pi_stage[js]);
        y_rep[n] = aft_rng(mu_base[n] + sc_n * stage_pos[s_rep + 1], sig_n, family);
      } else {
        real mu_n = mu_base[n] + sc_n * stage_pos[stage_lookup[n]];
        log_lik[n] = aft_pointwise_ll(y[n], mu_n, sig_n, event[n], family);
        mu_pred[n] = mu_n;
        y_rep[n] = aft_rng(mu_n, sig_n, family);
      }
    }
  }
}
