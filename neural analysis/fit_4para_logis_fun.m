function [StimRange, FitCurve, fit_model, fit_gof, fitted_parms] = fit_4para_logis_fun(TimeInterval,Performance_Long, middle_y)
%% This function is used to fit the four-parameter pyschometric curve
% Xiong Xiao @CEBSIT, 02/25/2022

%% Check the perceptual balance level
if nargin<3
    middle_y = 0.5;
end

%% Fit the pyschometric curve
TimeInterval = TimeInterval(:); % convert to column
Performance_Long = Performance_Long(:); % convert to column

model_fun = @(u,l,b,s,x) ((u-l)*(exp((x-b)./s)./(1+exp((x-b)./s)))+l); % four-parameter logistic function
UL = [Inf, Inf, max(TimeInterval), 100];
SP = [min(Performance_Long),max(Performance_Long) - min(Performance_Long), mean(TimeInterval), 1];
LM = [-Inf,-Inf, min(TimeInterval), 1e-6];

[fit_model,fit_gof] = fit(TimeInterval,Performance_Long,model_fun,'StartPoint',SP,'Upper',UL,'Lower',LM);

StimRange = linspace(min(TimeInterval)-0.1,max(TimeInterval)+0.1,100);
if failure_flag==0
    FitCurve = feval(fit_model,StimRange);
    FitCurve = FitCurve';
else
    FitCurve = nan(size(StimRange));
    fit_model = [];
    fit_gof = [];
end

%% Outputs of fitted parms
coeffvalues_all = coeffvalues(fit_model);
u = coeffvalues_all(1);
l = coeffvalues_all(2);
b = coeffvalues_all(3);
s = coeffvalues_all(4);

syms x
eqn = ((u-l)*(exp((x-b)./s)./(1+exp((x-b)./s)))+l) == middle_y;
pse = double(solve(eqn,x));
slope = (u-l)/(4*s);

fitted_parms = [u, l, b, s, pse, slope];

