function [sel, index] = plot_dashed(time_com, y, cc, line_width)
%% This functino is used to plot dashed line
% INPUTS:
%       time_com: {tt1, tt2, tt3} (1*n1, 1*n2, 1*n3, ...)
%       y: data (1*N)
%       cc: color (1*3)
% OUTPUTS:
%       sel:
%       index:
%
% by Xiong Xiao, 03/06/2025 @Shanghai

%% Set the default parameters
if nargin<3
    cc = [0 0 0];
end
if nargin<4
    line_width = 1.5;
end

%% assign index for each time point
sub_num = numel(time_com);
% sub_length = cellfun(@(x) length(x), time_com);
time0 = cell2mat(time_com);

sel = [];
index = zeros(1, length(time0));
for k=1:sub_num
    sel{k} = ismember(time0, time_com{k});
    index(sel{k}) = k;
end

%% Plot
hold on
for k=1:sub_num
    plot(time0(sel{k}), y(sel{k}), 'Color', cc, 'LineWidth', line_width);
end

