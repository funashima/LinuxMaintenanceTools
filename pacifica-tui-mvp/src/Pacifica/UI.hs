{-# LANGUAGE OverloadedStrings #-}

module Pacifica.UI
  ( drawUI
  , theMap
  , headerAttr
  , cursorAttr
  , runningAttr
  , warningAttr
  , infoAttr
  , errorAttr
  , majorAttr
  , minorAttr
  , patchAttr
  , revisionAttr
  , dimAttr
  ) where

import Brick
  ( AttrName
  , ViewportType(..)
  , Widget
  , attrName
  , hBox
  , str
  , txt
  , vBox
  , vLimit
  , viewport
  , withAttr
  , (<+>)
  )
import qualified Brick.AttrMap as A
import qualified Brick.Widgets.Border as B
import qualified Data.Text as T
import qualified Data.Vector as Vec
import qualified Graphics.Vty as V

import Data.Text (Text)

import Pacifica.AptCommand (renderCommand)
import Pacifica.Types
  ( AppState(..)
  , Mode(..)
  , Name(..)
  , PackageEntry(..)
  , PackageName(..)
  , VersionDiff(..)
  , keepLast
  , selectedPackageCount
  , tshow
  )

drawUI :: AppState -> [Widget Name]
drawUI st =
  [ B.borderWithLabel (str " Pacifica TUI ")
      $ vBox
          [ drawHelp
          , B.hBorder
          , drawStatus st
          , B.hBorder
          , drawLegend
          , B.hBorder
          , drawPackageTable st
          , B.hBorder
          , drawLogPane st
          ]
  ]

drawHelp :: Widget Name
drawHelp =
  str "q quit | j/k move | Space select | a all | c clear | u update+list | l list | g upgrade | r autoremove | f refresh"

drawStatus :: AppState -> Widget Name
drawStatus st =
  statusPrefix st <+> modeWidget st

statusPrefix :: AppState -> Widget Name
statusPrefix st =
  str "Packages: "
    <+> str (show (Vec.length (appPackages st)))
    <+> str " | Selected: "
    <+> str (show (selectedPackageCount st))
    <+> str " | Refresh after upgrade: "
    <+> str (if appRefreshAfter st then "ON" else "OFF")
    <+> str " | "

modeWidget :: AppState -> Widget Name
modeWidget st =
  case appMode st of
    Idle ->
      str "Status: idle"
    Running cmd ->
      withAttr runningAttr $ txt ("Running: " <> renderCommand cmd)
    ConfirmUpgrade pkgs ->
      withAttr warningAttr $
        txt ("Upgrade " <> tshow (length pkgs) <> " selected packages?  Enter=yes, Esc=no")
    ConfirmAutoremove pkgs ->
      withAttr warningAttr $
        txt ("Autoremove " <> tshow (length pkgs) <> " packages?  Enter=yes, Esc=no")
    InfoMode msg ->
      withAttr infoAttr $ txt msg
    ErrorMode msg ->
      withAttr errorAttr $ txt msg

drawLegend :: Widget Name
drawLegend =
  str "Diff: "
    <+> withAttr majorAttr (str "major")
    <+> str " "
    <+> withAttr minorAttr (str "minor")
    <+> str " "
    <+> withAttr patchAttr (str "patch")
    <+> str " "
    <+> withAttr revisionAttr (str "revision")
    <+> str " "
    <+> withAttr dimAttr (str "unselected")

drawPackageTable :: AppState -> Widget Name
drawPackageTable st =
  let header =
        withAttr headerAttr $
          hBox
            [ col 4 "Sel"
            , col 30 "Package"
            , col 22 "Current"
            , col 22 "Candidate"
            , col 8 "Arch"
            , txt "Origin"
            ]

      rows =
        if Vec.null (appPackages st)
          then [txt "No upgradable packages loaded yet."]
          else
            let visible = visibleRows 20 st
            in map (uncurry (drawPackageRow st)) visible
  in
    vLimit 22 $
      viewport PackageViewport Vertical $
        vBox (header : rows)

drawPackageRow :: AppState -> Int -> PackageEntry -> Widget Name
drawPackageRow st idx e =
  let selectedMark = if pkgSelected e then "[x]" else "[ ]"
      PackageName name = pkgName e
      base =
        hBox
          [ col 4 selectedMark
          , col 30 name
          , col 22 (pkgCurrent e)
          , col 22 (pkgCandidate e)
          , col 8 (pkgArch e)
          , txt (pkgOrigin e)
          ]

      attr
        | idx == appCursor st = cursorAttr
        | not (pkgSelected e) = dimAttr
        | otherwise = diffAttr (pkgDiff e)
  in
    withAttr attr base

visibleRows :: Int -> AppState -> [(Int, PackageEntry)]
visibleRows n st =
  let total = Vec.length (appPackages st)
      cur = appCursor st
      start = max 0 (min cur (max 0 (total - n)))
      end = min total (start + n)
  in
    [ (i, appPackages st Vec.! i) | i <- [start .. end - 1] ]

drawLogPane :: AppState -> Widget Name
drawLogPane st =
  let logs = Vec.toList $ keepLast 14 (appLogs st)
  in
    vLimit 14 $
      viewport LogViewport Vertical $
        vBox (map txt logs)

col :: Int -> Text -> Widget n
col n t =
  txt (padOrClip n t)

padOrClip :: Int -> Text -> Text
padOrClip n t =
  let clipped = T.take n t
      padLen = max 0 (n - T.length clipped)
  in clipped <> T.replicate padLen " "

theMap :: A.AttrMap
theMap =
  A.attrMap
    V.defAttr
    [ (headerAttr, V.withStyle V.defAttr V.bold)
    , (cursorAttr, V.withStyle V.defAttr V.reverseVideo)
    , (runningAttr, V.withForeColor V.defAttr V.yellow)
    , (warningAttr, V.withForeColor V.defAttr V.yellow)
    , (infoAttr, V.withForeColor V.defAttr V.green)
    , (errorAttr, V.withForeColor V.defAttr V.red)
    , (majorAttr, V.withForeColor V.defAttr V.red)
    , (minorAttr, V.withForeColor V.defAttr V.yellow)
    , (patchAttr, V.withForeColor V.defAttr V.cyan)
    , (revisionAttr, V.withForeColor V.defAttr V.blue)
    , (dimAttr, V.withStyle V.defAttr V.dim)
    ]

headerAttr, cursorAttr, runningAttr, warningAttr, infoAttr, errorAttr :: AttrName
majorAttr, minorAttr, patchAttr, revisionAttr, dimAttr :: AttrName

headerAttr = attrName "header"
cursorAttr = attrName "cursor"
runningAttr = attrName "running"
warningAttr = attrName "warning"
infoAttr = attrName "info"
errorAttr = attrName "error"
majorAttr = attrName "major"
minorAttr = attrName "minor"
patchAttr = attrName "patch"
revisionAttr = attrName "revision"
dimAttr = attrName "dim"

diffAttr :: VersionDiff -> AttrName
diffAttr Same = infoAttr
diffAttr Revision = revisionAttr
diffAttr Patch = patchAttr
diffAttr Minor = minorAttr
diffAttr Major = majorAttr
