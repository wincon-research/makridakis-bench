import numpy as np
def core_weights(g):
 return {'automotive':{'stable_flat':.30,'stable_rw':.15,'ss_log_2_0.75':.25,'ss_raw_2_0.75':.1,'snaive':.07,'nn0':.06,'lgb0_50':.07},'controls':{'stable_const':.32,'stable_flat':.08,'ss_log_1_1.15':.28,'lgb1_120':.14,'nn0':.08,'ets_log':.1},'pharmaceutical':{'ss_log_1_0':.36,'ss_raw_1_0.75':.15,'theta_raw':.18,'stable_react':.10,'stable_trend':.07,'nn1':.07,'lgb0_50':.07},'macroeconomic':{'arima_log':.25,'arima_raw':.25,'ss_log_2_0.75':.15,'nn2':.2,'lgb0_50':.1,'stable_react':.05},'paper':{'stable_trend':.4,'lgb0_50':.14,'ss_log_1_0.75':.24,'nn0':.05,'base':.10,'ets_raw':.07}}.get(g,{'ss_log_1_0.75':1.})
def wmix(preds,weights):
 return np.exp(sum(v*np.log(preds[k]) for k,v in weights.items())/sum(weights.values()))
def outer_weights(r):
 g=r['sector'];d=r['descr'];s=r['season_length']
 if g=='automotive':
  if 'Car model' in d:return {'rel_beta_adapt':.34,'rel_one_ss':.18,'phase_mix1':.30,'ens1':.1,'cp_2.5_1.2_2':.08}
  return {'phase_mix1':.43,'rel_beta_adapt':.24,'snaive':.13,'ens1':.20}
 if g=='pharmaceutical':
  if d.startswith('Industry'):return {'phase_mix1':.50,'ss_log_2_0.75':.16,'nn0':.12,'ens1':.12,'cp_0_1.2_0':.10}
  return {'rel_one_adapt':.22,'phase_mix1':.32,'ss_log_1_0':.18,'theta_log':.10,'ens1':.18}
 if g=='controls':
  if d.startswith('International'):return {'emp_nosea_4.5':.65,'emp_flat_1.25':.1,'cp_0_1.2_0':.08,'ens1':.17}
  if 'Trade' in d:return {'phase_mix1':.52,'co_damp_3_0.8':.26,'ens1':.12,'nn0':.10}
  if 'revenue' in d:return {'ss_raw_2_0':.26,'phase_mix1':.24,'co_damp_3_0.8':.18,'lgb1_120':.18,'ens1':.14}
  if 'shipments' in d:return {'lgb0_50':.24,'stable_rw':.22,'ss_log_1_0.75':.22,'ens1':.32}
  return {'phase_mix1':.40,'rel_beta_adapt':.18,'ens1':.22,'lgb1_120':.14,'co_flat_3_0':.06}
 if g=='paper':
  return {'phase_mix1':.21,'co_damp_3_0':.22,'cal':.19,'base':.16,'ens1':.22}
 if g=='macroeconomic':return {'dir_panel_3':.25,'arima_raw':.20,'ens1':.55}
 return {'ens1':1.}
