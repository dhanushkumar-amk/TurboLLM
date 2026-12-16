import { defineTheme } from '@astryxdesign/core/theme';
import { neutralTheme } from '@astryxdesign/theme-neutral';

export const turbollmTheme = defineTheme({
  name: 'turbollm',
  extends: neutralTheme,
  typography: {
    scale: { base: 15, ratio: 1.2 },
    body: {
      family: 'var(--font-dm-sans)',
      fallbacks: '-apple-system, BlinkMacSystemFont, system-ui, sans-serif',
      weight: 'normal',
    },
    heading: {
      family: 'var(--font-space-grotesk)',
      fallbacks: '-apple-system, BlinkMacSystemFont, system-ui, sans-serif',
      weight: 'medium',
      weights: { 1: 'medium', 2: 'medium', 3: 'medium', 4: 'semibold' },
    },
    code: {
      family: 'var(--font-ibm-plex-mono)',
      fallbacks: '"SF Mono", ui-monospace, Consolas, monospace',
    },
  },
  radius: { base: 4, multiplier: 1 },
  motion: { tempo: 0.9, character: 'crisp' },
  tokens: {
    '--color-background-body': ['#FFFFFF', '#050505'],
    '--color-background-surface': ['#FFFFFF', '#0C0B0B'],
    '--color-background-card': ['#FFFFFF', '#111010'],
    '--color-background-popover': ['#FFFFFF', '#181616'],
    '--color-background-muted': ['#F5F5F5', '#1A1818'],
    '--color-background-inverted': ['#111111', '#F5F2F0'],
    '--color-text-primary': ['#111111', '#F5F2F0'],
    '--color-text-secondary': ['#525252', '#ABA3A0'],
    '--color-text-disabled': ['#8C8C8C', '#706865'],
    '--color-text-accent': ['#D12C00', '#F03603'],
    '--color-icon-primary': ['#111111', '#F5F2F0'],
    '--color-icon-secondary': ['#525252', '#ABA3A0'],
    '--color-icon-accent': ['#D12C00', '#F03603'],
    '--color-accent': ['#F03603', '#F03603'],
    '--color-accent-muted': ['#F0360316', '#F0360324'],
    '--color-on-accent': ['#FFFFFF', '#FFFFFF'],
    '--color-border': ['#E5E5E5', '#242120'],
    '--color-border-emphasized': ['#D4D4D4', '#383230'],
    '--color-border-control': ['#A3A3A3', '#574D4A'],
    '--color-track': ['#E5E5E5', '#262221'],
    '--color-skeleton': ['#F0F0F0', '#1E1B1A'],
    '--color-overlay': ['#FFFFFFE6', '#050505CC'],
    '--color-overlay-hover': ['#1111110A', '#F5F2F00B'],
    '--color-overlay-pressed': ['#11111114', '#F5F2F014'],
    '--color-shadow': ['rgba(0, 0, 0, 0.06)', 'rgba(0, 0, 0, 0.65)'],
    '--focus-outline-color': 'var(--color-accent)',
    '--color-text-orange': ['#C22900', '#FF6B42'],
    '--color-background-orange': ['#F0360316', '#F0360322'],
    '--color-border-orange': ['#D93000', '#F03603'],
    '--color-text-cyan': ['#404040', '#C4BCB8'],
    '--color-background-cyan': ['#40404012', '#F5F2F012'],
    '--color-border-cyan': ['#737373', '#49413F'],
  },
  components: {
    button: {
      base: {
        borderRadius: 'var(--radius-element)',
        fontWeight: 'var(--font-weight-medium)',
        letterSpacing: '-0.01em',
      },
      'variant:primary': {
        backgroundColor: 'var(--color-accent)',
        color: 'var(--color-on-accent)',
      },
    },
    card: {
      base: {
        borderRadius: 'var(--radius-container)',
        borderColor: 'var(--color-border)',
        backgroundColor: 'var(--color-background-card)',
      },
    },
    badge: {
      base: {
        borderRadius: 'var(--radius-element)',
      },
    },
  },
});
