import React from 'react';
import { ArrowRight, Database, Cpu } from 'lucide-react';

interface EmptyStatePanelProps {
  variant: 'no-dataset' | 'no-model';
  title: string;
  description: string;
  actionLabel: string;
  onAction: () => void;
}

export const EmptyStatePanel: React.FC<EmptyStatePanelProps> = ({
  variant,
  title,
  description,
  actionLabel,
  onAction,
}) => {
  const Icon = variant === 'no-dataset' ? Database : Cpu;

  return (
    <div className="bg-white dark:bg-[#111827] border border-slate-200 dark:border-slate-800/80 rounded-xl p-10 flex flex-col items-center justify-center text-center max-w-2xl mx-auto my-8">
      <div className="w-12 h-12 rounded-lg bg-slate-100 dark:bg-slate-800/70 border border-slate-200 dark:border-slate-700/60 flex items-center justify-center mb-5 text-blue-600 dark:text-blue-400">
        <Icon className="w-6 h-6" />
      </div>
      <h2 className="text-xl font-semibold text-slate-900 dark:text-slate-100 mb-2 text-balance">{title}</h2>
      <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed max-w-lg mb-6">{description}</p>
      <button
        type="button"
        onClick={onAction}
        className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-blue-600 hover:bg-blue-500 text-white text-sm font-medium transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-400"
      >
        <span>{actionLabel}</span>
        <ArrowRight className="w-4 h-4" />
      </button>
    </div>
  );
};
