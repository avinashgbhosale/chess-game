import { useState } from 'react'
import Box from '@mui/material/Box'
import { GLYPHS, NAMES, isWhite, pieceSx } from './pieces.js'

const FILES = 'abcdefgh'
const LIGHT = '#ecebd0'
const DARK = '#739552'

export default function Board({ game, orientation, disabled, onMove }) {
  const [selected, setSelected] = useState(null)
  const active = selected && game.legal_moves[selected] ? selected : null
  const targets = active ? game.legal_moves[active] : []

  const ranks = orientation === 'white' ? [8, 7, 6, 5, 4, 3, 2, 1] : [1, 2, 3, 4, 5, 6, 7, 8]
  const files = orientation === 'white' ? [...FILES] : [...FILES].reverse()

  const tryMove = (from, to) => {
    const target = game.legal_moves[from]?.find((move) => move.to === to)
    if (!target) return false
    setSelected(null)
    onMove(from, to, target.promotion)
    return true
  }

  const click = (square) => {
    if (disabled) return
    if (active && tryMove(active, square)) return
    setSelected(game.legal_moves[square] && square !== active ? square : null)
  }

  return (
    <Box
      role="grid"
      aria-label="Chess board"
      sx={{
        display: 'grid',
        gridTemplateColumns: 'repeat(8, 1fr)',
        gridTemplateRows: 'repeat(8, 1fr)',
        width: '100%',
        aspectRatio: '1',
        borderRadius: 1,
        overflow: 'hidden',
        boxShadow: 6,
        containerType: 'inline-size',
      }}
    >
      {ranks.flatMap((rank, row) =>
        files.map((file, column) => {
          const square = `${file}${rank}`
          const symbol = game.pieces[square]
          const dark = (FILES.indexOf(file) + rank) % 2 === 1
          const target = targets.find((move) => move.to === square)
          const last = game.last_move && (game.last_move.from === square || game.last_move.to === square)
          const movable = !disabled && Boolean(game.legal_moves[square])
          let overlay = 'transparent'
          if (square === game.check_square) overlay = 'rgba(229, 57, 53, .75)'
          else if (square === active) overlay = 'rgba(255, 235, 59, .6)'
          else if (last) overlay = 'rgba(255, 235, 59, .35)'
          const label = dark ? LIGHT : DARK
          return (
            <Box
              key={square}
              role="gridcell"
              data-square={square}
              aria-label={symbol ? `${square}, ${isWhite(symbol) ? 'white' : 'black'} ${NAMES[symbol.toLowerCase()]}` : square}
              onClick={() => click(square)}
              onDragOver={(event) => active && event.preventDefault()}
              onDrop={(event) => {
                event.preventDefault()
                if (active) tryMove(active, square)
              }}
              sx={{
                position: 'relative',
                minHeight: 0,
                overflow: 'hidden',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                bgcolor: dark ? DARK : LIGHT,
                backgroundImage: `linear-gradient(${overlay}, ${overlay})`,
                cursor: movable || target ? 'pointer' : 'default',
              }}
            >
              {column === 0 && (
                <Box sx={{ position: 'absolute', top: '4%', left: '6%', fontSize: '2.4cqw', fontWeight: 700, color: label }}>
                  {rank}
                </Box>
              )}
              {row === 7 && (
                <Box sx={{ position: 'absolute', bottom: '2%', right: '6%', fontSize: '2.4cqw', fontWeight: 700, color: label }}>
                  {file}
                </Box>
              )}
              {symbol && (
                <Box
                  component="span"
                  draggable={movable}
                  onDragStart={(event) => {
                    event.dataTransfer.setData('text/plain', square)
                    event.dataTransfer.effectAllowed = 'move'
                    setSelected(square)
                  }}
                  sx={{ ...pieceSx(isWhite(symbol)), fontSize: '9.5cqw', cursor: movable ? 'grab' : 'inherit' }}
                >
                  {GLYPHS[symbol.toLowerCase()]}
                </Box>
              )}
              {target && (
                <Box
                  data-target
                  sx={
                    target.capture
                      ? { position: 'absolute', inset: '4%', borderRadius: '50%', border: '0.9cqw solid rgba(0,0,0,.28)' }
                      : { position: 'absolute', width: '30%', height: '30%', borderRadius: '50%', bgcolor: 'rgba(0,0,0,.28)' }
                  }
                />
              )}
            </Box>
          )
        }),
      )}
    </Box>
  )
}
