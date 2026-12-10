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
    '--color-background-body': ['#F4F7F6', '#090B0C'],
    '--color-background-surface': ['#FFFFFF', '#101416'],
    '--color-background-card': ['#FFFFFF', '#14191C'],
    '--color-background-popover': ['#FFFFFF', '#1A2024'],
    '--color-background-muted': ['#EBF0EE', '#1A2124'],
    '--color-background-inverted': ['#0D1214', '#EEF4F1'],
    '--color-text-primary': ['#0C1412', '#EFF5F2'],
    '--color-text-secondary': ['#4A5A56', '#9FB0AC'],
    '--color-text-disabled': ['#8A9995', '#687976'],
    '--color-text-accent': ['#0E6B4D', '#9CF0CF'],
    '--color-icon-primary': ['#0C1412', '#EFF5F2'],
    '--color-icon-secondary': ['#4A5A56', '#9FB0AC'],
    '--color-icon-accent': ['#0E6B4D', '#9CF0CF'],
    '--color-accent': ['#117A58', '#A7F3D0'],
    '--color-accent-muted': ['#117A581F', '#A7F3D022'],
    '--color-on-accent': ['#FFFFFF', '#081C15'],
    '--color-border': ['#D6DFDC', '#222B2E'],
    '--color-border-emphasized': ['#BAC6C2', '#334145'],
    '--color-border-control': ['#98A8A3', '#495A5F'],
    '--color-track': ['#D6DFDC', '#253033'],
    '--color-skeleton': ['#DDE5E2', '#20292C'],
    '--color-overlay': ['#090B0C66', '#050708B3'],
    '--color-overlay-hover': ['#0C14120A', '#EFF5F20B'],
    '--color-overlay-pressed': ['#0C141214', '#EFF5F214'],
    '--color-shadow': ['rgba(9, 15, 13, 0.08)', 'rgba(0, 0, 0, 0.45)'],
    '--focus-outline-color': 'var(--color-accent)',
    '--color-text-cyan': ['#0B5D73', '#8CE0EC'],
    '--color-background-cyan': ['#0B5D731E', '#8CE0EC1E'],
    '--color-border-cyan': ['#0B5D73', '#52B7C6'],
    '--color-text-teal': ['#0E6B4D', '#A7F3D0'],
    '--color-background-teal': ['#0E6B4D1E', '#A7F3D01C'],
    '--color-border-teal': ['#0E6B4D', '#5CCCA3'],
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
