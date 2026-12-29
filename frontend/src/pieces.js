// The solid glyphs are used for both sides and coloured in CSS, so the two sets match.
export const GLYPHS = { k: '♚', q: '♛', r: '♜', b: '♝', n: '♞', p: '♟' }
export const NAMES = { k: 'king', q: 'queen', r: 'rook', b: 'bishop', n: 'knight', p: 'pawn' }

export const isWhite = (symbol) => symbol === symbol.toUpperCase()

export const pieceSx = (white) => ({
  color: white ? '#fafafa' : '#1c1c1c',
  WebkitTextStroke: white ? '1.2px #1c1c1c' : '1.2px #000',
  textShadow: '0 2px 3px rgba(0,0,0,.35)',
  fontFamily: '"Noto Sans Symbols 2", "Segoe UI Symbol", "DejaVu Sans", "Arial Unicode MS", sans-serif',
  lineHeight: 1,
  userSelect: 'none',
  // Stops phones from swapping the pawn for a colour emoji.
  fontVariantEmoji: 'text',
})
