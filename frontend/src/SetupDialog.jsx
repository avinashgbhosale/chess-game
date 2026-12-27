import { useState } from 'react'
import Button from '@mui/material/Button'
import Dialog from '@mui/material/Dialog'
import DialogActions from '@mui/material/DialogActions'
import DialogContent from '@mui/material/DialogContent'
import DialogTitle from '@mui/material/DialogTitle'
import FormControl from '@mui/material/FormControl'
import FormControlLabel from '@mui/material/FormControlLabel'
import FormLabel from '@mui/material/FormLabel'
import MenuItem from '@mui/material/MenuItem'
import Radio from '@mui/material/Radio'
import RadioGroup from '@mui/material/RadioGroup'
import Stack from '@mui/material/Stack'
import TextField from '@mui/material/TextField'
import ToggleButton from '@mui/material/ToggleButton'
import ToggleButtonGroup from '@mui/material/ToggleButtonGroup'
import Typography from '@mui/material/Typography'
import ComputerIcon from '@mui/icons-material/Computer'
import PeopleIcon from '@mui/icons-material/People'

export default function SetupDialog({ open, options, busy, canCancel, onCancel, onStart }) {
  const [mode, setMode] = useState('pvc')
  const [level, setLevel] = useState(options.default_level)
  const [style, setStyle] = useState(options.default_style)
  const [color, setColor] = useState('white')

  const start = () => {
    if (mode === 'pvp') return onStart({ mode })
    const human_color = color === 'random' ? (Math.random() < 0.5 ? 'white' : 'black') : color
    onStart({ mode, level, style, human_color })
  }

  return (
    <Dialog open={open} onClose={canCancel ? onCancel : undefined} fullWidth maxWidth="xs" slotProps={{ paper: { sx: { mx: 1.5, width: 'calc(100% - 24px)' } } }}>
      <DialogTitle>New game</DialogTitle>
      <DialogContent>
        <Stack spacing={3} sx={{ pt: 1 }}>
          <ToggleButtonGroup exclusive fullWidth color="primary" value={mode} sx={{ '& .MuiToggleButton-root': { px: 1, minWidth: 0, flexWrap: 'wrap' } }} onChange={(_, value) => value && setMode(value)}>
            <ToggleButton value="pvp">
              <PeopleIcon sx={{ mr: 1 }} /> Two players
            </ToggleButton>
            <ToggleButton value="pvc">
              <ComputerIcon sx={{ mr: 1 }} /> Computer
            </ToggleButton>
          </ToggleButtonGroup>

          {mode === 'pvp' ? (
            <Typography color="text.secondary">Two people take turns on this screen. White moves first.</Typography>
          ) : (
            <>
              <FormControl>
                <FormLabel id="level-label">Difficulty</FormLabel>
                <RadioGroup aria-labelledby="level-label" value={level} onChange={(event) => setLevel(event.target.value)}>
                  {options.levels.map((item) => (
                    <FormControlLabel
                      key={item.key}
                      value={item.key}
                      control={<Radio size="small" />}
                      label={
                        <>
                          {item.label}{' '}
                          <Typography component="span" variant="body2" color="text.secondary">
                            {item.description}
                          </Typography>
                        </>
                      }
                    />
                  ))}
                </RadioGroup>
              </FormControl>

              <TextField
                select
                label="Computer's style"
                value={style}
                onChange={(event) => setStyle(event.target.value)}
                helperText={options.styles.find((item) => item.key === style)?.description}
              >
                {options.styles.map((item) => (
                  <MenuItem key={item.key} value={item.key}>
                    {item.label}
                  </MenuItem>
                ))}
              </TextField>

              <FormControl>
                <FormLabel id="color-label">You play</FormLabel>
                <ToggleButtonGroup
                  exclusive
                  fullWidth
                  size="small"
                  aria-labelledby="color-label"
                  value={color}
                  onChange={(_, value) => value && setColor(value)}
                  sx={{ mt: 1 }}
                >
                  <ToggleButton value="white">White</ToggleButton>
                  <ToggleButton value="black">Black</ToggleButton>
                  <ToggleButton value="random">Random</ToggleButton>
                </ToggleButtonGroup>
              </FormControl>
            </>
          )}
        </Stack>
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2 }}>
        {canCancel && <Button onClick={onCancel}>Cancel</Button>}
        <Button variant="contained" onClick={start} loading={busy}>
          Start game
        </Button>
      </DialogActions>
    </Dialog>
  )
}
