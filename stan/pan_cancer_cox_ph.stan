functions {
  real cox_rng(real eta, row_vector lam, vector cutpoints, vector widths, int B) {
    real U = exponential_rng(1.0) * exp(-eta);
    for (b in 1:(B - 1)) {
      real cap = lam[b] * widths[b];
      if (U <= cap) {
        return log(fmax(cutpoints[b] + U / lam[b], 1e-4));
      }
      U -= cap;
    }
    return log(fmax(cutpoints[B] + U / lam[B], 1e-4));
  }
}

data {
  int<lower=1, upper=4> inter_prior;        // 1=Ridge, 2=Cauchy HS, 3=Student-t4, 4=Skeptical Normal(0, inter_prior_sd)
  int<lower=1> N;
  int<lower=1> M;
  int<lower=1> J;
  int<lower=1> J_staged;
  int<lower=1> P_age;
  int<lower=1> P_cov;

  int<lower=2> B;
  vector[B] cutpoints;
  vector<lower=0>[B - 1] widths;
  array[N] int<lower=1, upper=B> interval_idx;
  matrix<lower=0>[N, B] exposure;

  matrix[N, M] X_feat;
  vector<lower=0>[M] prior_scale_mult;
  vector<lower=0, upper=1>[N] radiation;
  matrix[N, P_age] X_age;
  matrix[N, P_cov] X_cov;
  vector<lower=0>[P_cov] cov_prior_sd;

  vector[N] y;
  array[N] int<lower=0, upper=1> event;
  array[N] int<lower=1, upper=J> cancer_idx;

  array[N] int<lower=0, upper=2> stage_cat;
  array[N] int<lower=0, upper=4> stage;
  array[J] int<lower=0, upper=J_staged> staged_cancer_map;
  array[J_staged, 4] int<lower=0> stage_counts;

  int<lower=0> N_det_obs;
  array[N_det_obs] int<lower=1, upper=N> idx_det_obs;
  int<lower=0> N_det_cens;
  array[N_det_cens] int<lower=1, upper=N> idx_det_cens;
  int<lower=0> N_latent;
  array[N_latent] int<lower=1, upper=N> idx_latent;

  real<lower=0> inter_prior_sd;
  real<lower=0> p0;
  real<lower=0> slab_scale;
  real<lower=1> slab_df;
  real<lower=1> N_eff_inter;
}

transformed data {
  matrix[N, M] X_feat_rad = diag_pre_multiply(radiation, X_feat);
  real slab_scale_sq = square(slab_scale);
  real half_slab_df = 0.5 * slab_df;
  real inv_sqrt_N_eff = 1.0 / sqrt(N_eff_inter);
  real inv_sqrt_M = inv_sqrt(1.0 * M);
  real p0_ratio = (M > p0) ? (p0 / (M - p0)) : 1.0;
  array[N] int<lower=1, upper=5> stage_lookup;
  for (n in 1:N) stage_lookup[n] = stage[n] + 1;
}

parameters {
  real mu_log_h0_raw;
  real<lower=0> tau_rw_raw;
  vector[B - 1] z_rw;
  real<lower=0> tau_h0_shape_raw;
  matrix[J, B] z_h0_shape;

  real mu_rad_raw;
  vector<lower=0>[2] tau_cancer_raw;
  cholesky_factor_corr[2] L_cancer;
  matrix[2, J] z_cancer;

  vector[P_age] beta_age_raw;
  vector[P_cov] beta_cov_raw;
  real beta_stage_raw;
  real beta_stage_rad_raw;
  simplex[3] delta_stage;
  array[J_staged] simplex[4] pi_stage;

  real<lower=0> tau_feat_raw;
  vector[M] z_feat;

  vector[M] z_inter;
  real<lower=0> tau_inter_raw;
  vector<lower=0>[M] lambda_inter;
  real<lower=0> caux_inter;
}

transformed parameters {
  real mu_log_h0 = -1.5 + 0.5 * mu_log_h0_raw;
  real<lower=0> tau_rw = 0.2 * tau_rw_raw;
  real<lower=0> tau_h0_shape = 0.2 * tau_h0_shape_raw;

  // Weakly informative treatment main effects (scaled for smooth Cox PH initialization)
  real mu_rad = 0.25 * mu_rad_raw;
  vector<lower=0>[2] tau_cancer = 0.25 * tau_cancer_raw;
  real beta_stage = 0.5 + 0.25 * beta_stage_raw;
  real beta_stage_rad = 0.25 * beta_stage_rad_raw;

  real<lower=0> tau_feat = 0.25 * tau_feat_raw;
  real<lower=0> tau_inter = 0.25 * tau_inter_raw;

  vector[P_age] beta_age;
  vector[P_cov] beta_cov = (0.4 * cov_prior_sd) .* beta_cov_raw;

  vector[B] global_log_h0;
  vector[J] alpha_j;
  vector[J] beta_rad_j;
  matrix[J, B] log_lambda;
  matrix<lower=0>[J, B] lambda;
  vector[5] stage_pos;

  vector[M] beta_feat = (tau_feat * inv_sqrt_M * prior_scale_mult) .* z_feat;
  vector[M] beta_inter;

  beta_age[1] = 0.2 * beta_age_raw[1];
  if (P_age > 1) beta_age[2:P_age] = 0.1 * beta_age_raw[2:P_age];

  global_log_h0[1] = mu_log_h0;
  for (b in 2:B) global_log_h0[b] = global_log_h0[b - 1] + tau_rw * z_rw[b - 1];

  {
    matrix[2, J] cancer_eff = diag_pre_multiply(tau_cancer, L_cancer) * z_cancer;
    alpha_j = cancer_eff[1]';
    beta_rad_j = mu_rad + cancer_eff[2]';
  }
  for (j in 1:J) {
    for (b in 1:B) log_lambda[j, b] = global_log_h0[b] + alpha_j[j] + tau_h0_shape * z_h0_shape[j, b];
  }
  lambda = exp(log_lambda);

  stage_pos[1] = 0.0;
  stage_pos[2] = -0.5;
  stage_pos[3] = delta_stage[1] - 0.5;
  stage_pos[4] = delta_stage[1] + delta_stage[2] - 0.5;
  stage_pos[5] = 0.5;

  if (inter_prior == 1) {
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* z_inter;
  } else if (inter_prior == 2) {
    real tau0 = p0_ratio * inv_sqrt_N_eff;
    real t_tau = tau0 * tau_inter_raw;
    real c2 = slab_scale_sq * caux_inter;
    vector[M] lsq = square(lambda_inter);
    vector[M] l_tilde = sqrt(c2 * lsq ./ (c2 + square(t_tau) * lsq));
    beta_inter = z_inter .* ((t_tau * prior_scale_mult) .* l_tilde);
  } else if (inter_prior == 3) {
    beta_inter = (tau_inter * inv_sqrt_M * prior_scale_mult) .* (z_inter .* sqrt(lambda_inter));
  } else {
    // Direct skeptical prior on EACH Gene x Radiation interaction: N(0, inter_prior_sd)
    beta_inter = (inter_prior_sd * prior_scale_mult) .* z_inter;
  }
}

model {
  mu_log_h0_raw ~ normal(0.0, 3.0);
  tau_rw_raw ~ normal(0.0, 2.5);
  z_rw ~ std_normal();
  tau_h0_shape_raw ~ normal(0.0, 2.5);
  to_vector(z_h0_shape) ~ std_normal();

  // Weakly informative treatment main effects: mu_rad ~ N(0, 0.75), tau_cancer ~ half-N(0, 1.0)
  mu_rad_raw ~ normal(0.0, 3.0);
  tau_cancer_raw ~ normal(0.0, 4.0);
  L_cancer ~ lkj_corr_cholesky(2.0);
  to_vector(z_cancer) ~ std_normal();

  beta_age_raw ~ normal(0.0, 2.5);
  beta_cov_raw ~ normal(0.0, 2.5);          // => beta_cov ~ N(0, cov_prior_sd)
  beta_stage_raw ~ normal(0.0, 4.0);
  beta_stage_rad_raw ~ normal(0.0, 2.0);    // => beta_stage_rad ~ N(0, 0.5)
  delta_stage ~ dirichlet(rep_vector(2.0, 3));
  for (js in 1:J_staged) {
    pi_stage[js] ~ dirichlet(rep_vector(1.0, 4));
    stage_counts[js] ~ multinomial(pi_stage[js]);
  }

  tau_feat_raw ~ normal(0.0, 4.0);
  z_feat ~ std_normal();
  z_inter ~ std_normal();

  if (inter_prior == 1) {
    tau_inter_raw ~ normal(0.0, 4.0);
    lambda_inter ~ normal(0.0, 1.0);
    caux_inter ~ normal(0.0, 1.0);
  } else if (inter_prior == 2) {
    lambda_inter ~ cauchy(0.0, 1.0);
    tau_inter_raw ~ cauchy(0.0, 1.0);
    caux_inter ~ inv_gamma(half_slab_df, half_slab_df);
  } else if (inter_prior == 3) {
    tau_inter_raw ~ normal(0.0, 4.0);
    lambda_inter ~ inv_gamma(2.0, 2.0);
    caux_inter ~ normal(0.0, 1.0);
  } else {
    tau_inter_raw ~ normal(0.0, 1.0);
    lambda_inter ~ normal(0.0, 1.0);
    caux_inter ~ normal(0.0, 1.0);
  }

  vector[N] eta_base = beta_rad_j[cancer_idx] .* radiation
                     + X_age * beta_age
                     + X_cov * beta_cov
                     + X_feat * beta_feat
                     + X_feat_rad * beta_inter;
  vector[N] stage_coef = beta_stage + beta_stage_rad * radiation;
  vector[N] eta_det = eta_base + stage_coef .* stage_pos[stage_lookup];
  vector[N] exp_eta_det = exp(eta_det);

  vector[N] log_h0_n;
  for (n in 1:N) log_h0_n[n] = log_lambda[cancer_idx[n], interval_idx[n]];
  vector[N] H0_n = rows_dot_product(exposure, lambda[cancer_idx]);

  if (N_det_obs > 0) {
    target += sum(log_h0_n[idx_det_obs] + eta_det[idx_det_obs]
                  - H0_n[idx_det_obs] .* exp_eta_det[idx_det_obs]
                  + y[idx_det_obs]);
  }
  if (N_det_cens > 0) {
    target += -sum(H0_n[idx_det_cens] .* exp_eta_det[idx_det_cens]);
  }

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
  real rho_alpha_rad = L_cancer[2, 1];
  vector[M] kappa_inter;
  real m_eff_inter;
  vector[N] log_lik;
  vector[N] mu_pred;
  vector[N] y_rep;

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
