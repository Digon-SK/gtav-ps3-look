# gtav-ps3-look

Herramientas para que **GTA V Legacy (PC)** se vea como la versión de **vieja generación (PS3)**,
modificando los shaders de PC con las fórmulas y valores de los shaders de PS3.

> **Este repositorio no contiene ningún archivo del juego.** Ni shaders (de PC o de consola),
> ni archivos `.rpf`, ni datos, ni claves de cifrado. Todo lo que generan estas herramientas sale
> de tu propia copia del juego y es obra protegida de Rockstar Games: no lo subas ni lo compartas.

## Enfoque: recrear, no portear

Traducir el código de PS3 y ejecutarlo en el motor de PC no funciona bien: el motor de PC prepara
los buffers, el stencil, la ropa, la vegetación y las constantes de otra forma, y aparecen errores
(objetos negros o blancos, geometría con picos, brillos disparados).

Así que se hace al revés:

1. Los **shaders de PC** son la base: ya leen correctamente todos los datos del motor.
2. Los **shaders de PS3** son la referencia: se traducen solo para *medir* qué calculan.
3. Donde PS3 calcula algo distinto, se cambia **esa parte** de la fórmula en el shader de PC.
4. Cada cambio se verifica en la GPU antes de aceptarlo.

## Piezas principales

| Script | Qué hace |
|---|---|
| `dxbc_hlsl.py` | Descompila shaders de PC (DXBC SM4/SM5, pixel y vertex) a HLSL. Recompilado, da los mismos píxeles **bit a bit** que el original. |
| `pc_edit.py` | Aplica los cambios de PS3 a los shaders de PC y los verifica (ver abajo). |
| `ps3_diffmap.py` | Mapa de diferencias: dibuja cada pase con el pipeline de PS3 y el de PC con los mismos datos y lista qué canales de salida difieren. |
| `cgx.py`, `rsx.py`, `hlsl_gen.py` | Lectura de los shaders de PS3 (Cg/RSX) y traducción a HLSL, usada como referencia. |
| `ps_validate.py`, `vs_validate.py` | Bancos de prueba en la GPU (D3D11): comparan salidas por píxel / posiciones con datos variados y los valores por defecto reales de los materiales. |
| `fxc_pc.py`, `dxbc.py`, `d3dc.py` | Lectura/escritura de efectos `.fxc` de PC, reflexión DXBC, compilador y desensamblador de D3D. |
| `pc_rpf.py`, `rpf_repack.py`, `rpf_patch.py` | Lectura y reempaquetado de archivos RPF7 de PC (la clave se deriva de tu propio ejecutable). |
| `rpf7_ps3.py`, `x360_god.py` | Lectura de archivos de PS3 y de contenedores Games on Demand de Xbox 360. |
| `data_port.py`, `data_ps3_fixups.py` | Pasan los datos visuales de PS3 (timecycle, visualsettings, nubes, clima) a los archivos de PC. |

El resto de scripts (`port.py`, `edge_*`, `spu.py`, `ps3_veg.py`…) son del primer enfoque (traducir
y ejecutar el código de PS3) y de la investigación de la geometría de PS3; se conservan como
referencia.

## Cómo se verifica cada cambio

- El shader de PC descompilado tiene que ser **idéntico** al original (firma y píxeles).
- **Reglas manuales** (p. ej. luz ambiental artificial): solo puede cambiar el canal declarado;
  todos los demás tienen que seguir idénticos a PC.
- **Cambios guiados por PS3**: se dibujan el original y el modificado frente a la referencia de
  PS3; el cambio se acepta solo si el resultado **se acerca a PS3** y **ningún canal se aleja**.
- Lo que no se puede verificar (instrucciones aún no soportadas, pases que no dibujan nada con
  los datos de prueba) se queda como en PC.

## Diferencias de PS3 recreadas hasta ahora

| Familia | Diferencia | Cambio en el shader de PC |
|---|---|---|
| Peds, árboles, vehículos | PC reduce la luz ambiental artificial del GBuffer con `saturate(globalScalars2.z + gDirectionalAmbientColour.w)`; PS3 no | ese factor = 1 |
| Vehículos | PC reduce el mojado con `(1 − globalScalars2.z)`; PS3 aplica el mojado completo | `globalScalars2.z` = 0 |
| Árboles (vertex shader) | PC añade flexión de ramas (`branchBendEtc_*`, ruido 3D) sobre el micromovimiento; PS3 solo tiene micromovimiento y empuje | peso de flexión = 0 |

Los materiales estándar (edificios, suelo, objetos) ya calculan lo mismo en PS3 y PC. El post
procesado (tonemapping) usa la misma curva; la diferencia está en los datos, que se pasan con
`data_port.py`.

**Estado:** trabajo en curso. Los cambios están verificados con los bancos de prueba, pero no
todos se han comprobado en el juego.

## Requisitos

- Windows (D3D11 y `d3dcompiler_47.dll` para compilar y validar en la GPU).
- Python 3.11+, `numpy`, `pycryptodome`.
- Tu copia de GTA V Legacy de PC y, como referencia, tu propio volcado de la versión de PS3.

## Uso (resumen)

```text
# 1. Extraer los efectos de PC de update2.rpf a una carpeta (pc_rpf.py)
# 2. Extraer los shaders de PS3 (.cgx) de tu volcado (rpf7_ps3.py)
# 3. Generar los shaders de PC modificados:
python -I scripts/pc_edit.py <shaders_pc> <vacía> <salida> <shaders_ps3>
# 4. Reempaquetar sobre update2.rpf y poner el resultado en mods/update/:
python -I scripts/rpf_repack.py <update2.rpf original> <salida.rpf> common/shaders/win32_40_final=<salida>
```

Usa siempre una carpeta `mods` (OpenIV / ASI loader) y conserva los archivos originales.
