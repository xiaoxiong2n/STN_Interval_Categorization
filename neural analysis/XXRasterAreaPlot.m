% XXRASTERAREAPLOT.M Display spike rasters.
%   XXRASTERAREAPLOT(Fx,Fy,plotcolor,plotwidth) Plots the rasters of spiketime.
% Input:  plotwidth=1;     % spike thickness
%         plotcolor='k';   % spike color      
%       
%   Example:
%          t=[10 250 9000 1300,1600,2405,2900];
%          XXrasterplot(t,3,1000)
%

% Xiong Xiao; July 20, 2013
% hustfliee@gmail.com
% Institute of Neuroscience, Shanghai

function XXRasterAreaPlot(Fx,Fy,plotcolor,plotwidth,AAx,AAy,AflagColor,Transparency)
%%%%%%%%% Code Begins %%%%%%%%%%%%
% plot spikes
trialgap=1.0;    % distance between trials
numspikes=length(Fx);

xx=ones(3*numspikes,1)*nan;
yy=ones(3*numspikes,1)*nan;

yy(1:3:3*numspikes)=(Fy-1)*trialgap;
yy(2:3:3*numspikes)=yy(1:3:3*numspikes)+0.75;

xx(1:3:3*numspikes)=Fx;
xx(2:3:3*numspikes)=Fx;
plot(xx, yy, plotcolor, 'linewidth',plotwidth);
hold on

for ii=1:length(AAy)
    Ax=[AAx(ii,:),fliplr(AAx(ii,:))];
    Ay=[(AAy(ii)-1)*trialgap,(AAy(ii)-1)*trialgap,(AAy(ii)-1)*trialgap+0.75,(AAy(ii)-1)*trialgap+0.75];
    h2=area(Ax,Ay);
    hold on
    set(h2,'facecolor',AflagColor,'edgecolor','none','LineWidth',0.1)
    alpha(Transparency)  % set the transparency
end
hold off

end


